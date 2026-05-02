"""
V2 (TimeBit) + **Linear (no-Conv) frontend** on UCF101 — Phase C ablation 1.

目的：测试 ConvFrontend 的 spatial inductive bias 是否对 V2 准确率必要。
将 ConvFrontend(3→16→pool→32→pool→128) 替换为单层 BitLinear(12288→128)，
其他 setup 与 train_ucf101_v2_conv.py 完全相同。

Reviewer-facing question: "Is the temporal mechanism doing the work, or is the
Conv frontend doing all of it?" — this ablation isolates that.
"""

import copy
import time


import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).parent.parent))
# 让 train 脚本能从子目录 import 父目录的 timebit_model_video

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

# 输入尺寸固定（B=8, T=64, C=3, H=W=64）→ cudnn benchmark 自动选最优 conv 算法
torch.backends.cudnn.benchmark = True

from timebit_model_video import (
    CONFIG_VIDEO_30FPS,
    BitLinear,
    TriggeredTimeBitMLP,
    make_static_clip,
    make_blank_clip,
    video_augment_train,
)
from ucf101_dataset import UCF101ActionDataset, UCF101_CLASSES


# ============================================================
# Ablation 1 — V2 with **single BitLinear** frontend (no Conv).
# ConvFrontend(3→16→pool→32→pool→8192→128) is replaced by
# a single BitLinear(C*H*W → 128) projection. Removes spatial inductive
# bias; tests whether the temporal mechanism alone carries the V2 result.
# ============================================================
class V2WithLinear(nn.Module):
    def __init__(self,
                 num_classes: int,
                 frontend_out_dim: int = 128,
                 hidden_dim: int = 128,
                 spatial_h: int = 64, spatial_w: int = 64,
                 in_channels: int = 3,
                 time_config = CONFIG_VIDEO_30FPS,
                 use_delta_trigger: bool = True,
                 quantize_frontend: bool = True,
                 share_scheme: str = "per_weight",
                 learnable_threshold: bool = False,
                 dropout: float = 0.0):
        super().__init__()
        self.spatial_h = spatial_h
        self.spatial_w = spatial_w
        self.in_channels = in_channels
        self.dropout_p = dropout
        in_dim = in_channels * spatial_h * spatial_w
        # quantize_frontend kept as kwarg for symmetry with V2WithConv;
        # in this ablation the frontend is always BitLinear (1.58-bit).
        # An FP32 nn.Linear baseline would compare apples-to-oranges with
        # the rest of the 1.58-bit pipeline.
        assert quantize_frontend, "Linear ablation always uses 1.58-bit BitLinear frontend"
        self.frontend = BitLinear(in_dim, frontend_out_dim)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        self.temporal = TriggeredTimeBitMLP(
            input_dim=frontend_out_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            time_config=time_config,
            use_delta_trigger=use_delta_trigger,
            share_scheme=share_scheme,
            learnable_threshold=learnable_threshold,
        )

    def forward(self, x: torch.Tensor, collect_stats: bool = False):
        B, T, F_dim = x.shape
        x_flat = x.view(B * T, F_dim)
        feats = self.frontend(x_flat)
        feats = self.dropout(feats)
        feats = feats.view(B, T, -1)
        return self.temporal(feats, collect_stats=collect_stats)

    def reset_all_stats(self):
        self.temporal.reset_all_stats()
    def get_layer_stats(self):
        return self.temporal.get_layer_stats()
    def get_time_distribution(self):
        return self.temporal.get_time_distribution()

    @property
    def input_layer(self):
        return self.temporal.input_layer
    @property
    def hidden_layer(self):
        return self.temporal.hidden_layer


# ============================================================
# 评估
# ============================================================
def evaluate(model, loader, device, condition_name="motion", transform_fn=None,
             use_amp=True):
    model.eval()
    model.reset_all_stats()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if transform_fn is not None:
                x = transform_fn(x)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16,
                                    enabled=(use_amp and device.type == "cuda")):
                logits = model(x, collect_stats=True)
            correct += (logits.argmax(1) == y).sum().item()
            total   += y.size(0)
    stats = model.get_layer_stats()
    return {
        "condition": condition_name,
        "accuracy": correct / total,
        "input":  stats["input"],
        "hidden": stats["hidden"],
    }


# ============================================================
# 训练
# ============================================================
def train(n_epochs=20, batch_size=16, lr=1e-3,
          weight_decay=1e-4, use_cosine=True, use_augment=True,
          frontend_out_dim=128, hidden_dim=128,
          T=64, resolution=64, in_channels=3,
          quantize_frontend=True,
          share_scheme="per_weight", learnable_threshold=False,
          dropout=0.0,
          use_amp=True, eval_every=2, num_workers=4,
          seed=0,
          use_optim_compile=False):
    # B=16 比 B=8 训练时间几乎砍半（per-batch 时间只 +6%）。peak ~2GB on 8GB GPU 安全。
    """UCF101 默认 T=64 epoch=20（数据多了，每 epoch 慢，先用较小预算验证机制）。"""
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  {torch.cuda.get_device_name(0)}  "
              f"VRAM={torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")
    print(CONFIG_VIDEO_30FPS.summary())
    print()

    train_ds = UCF101ActionDataset("./data/UCF-101", split="train", T=T,
                                   resolution=resolution, in_channels=in_channels,
                                   temporal_jitter=True)
    test_ds  = UCF101ActionDataset("./data/UCF-101", split="test",  T=T,
                                   resolution=resolution, in_channels=in_channels,
                                   temporal_jitter=False)

    n_workers = num_workers if device.type == "cuda" else 0
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=n_workers, pin_memory=(device.type == "cuda"),
                              persistent_workers=(n_workers > 0))
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=max(2, n_workers // 2),
                              pin_memory=(device.type == "cuda"),
                              persistent_workers=(n_workers > 0))

    model = V2WithLinear(
        num_classes=len(UCF101_CLASSES),
        frontend_out_dim=frontend_out_dim, hidden_dim=hidden_dim,
        spatial_h=resolution, spatial_w=resolution,
        in_channels=in_channels,
        time_config=CONFIG_VIDEO_30FPS,
        use_delta_trigger=True,
        quantize_frontend=quantize_frontend,
        share_scheme=share_scheme,
        learnable_threshold=learnable_threshold,
        dropout=dropout,
    ).to(device)

    if use_optim_compile:
        # optim/ Tier 2: torch.compile wrapper — see optim/timebit_compile.py
        # Speedup ~5× over Tier 1 alone on RTX 5070 Laptop (UCF101 V2 1.58-bit).
        # Numerical equivalence verified up to 5-epoch sanity check; differences
        # in train_acc are within seed noise (< 2pp per epoch).
        from optim.timebit_compile import wrap_with_compile
        # mode=default works after .item() refactor (stats now use GPU buffer
        # tensors, no CPU sync inside forward).
        model = wrap_with_compile(model)

    n_params = sum(p.numel() for p in model.parameters())
    n_frontend = sum(p.numel() for p in model.frontend.parameters())
    n_temporal = sum(p.numel() for p in model.temporal.parameters())
    n_time_logits = (model.temporal.input_layer.time_logits.numel() +
                     model.temporal.hidden_layer.time_logits.numel())
    qc_str = "1.58-bit (quantized)"
    print(f"Model: V2WithLinear (BitLinear {in_channels*resolution*resolution}→{frontend_out_dim} [{qc_str}] → temporal {hidden_dim} → {len(UCF101_CLASSES)})")
    print(f"  share_scheme: {share_scheme}  learnable_threshold: {learnable_threshold}  dropout: {dropout}")
    print(f"  total params:     {n_params:>9,}")
    print(f"  frontend params:  {n_frontend:>9,}")
    print(f"  temporal params:  {n_temporal:>9,}")
    print(f"  └─ time_logits:   {n_time_logits:>9,}  ({n_time_logits/n_params*100:.1f}% of total)")
    print()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    # eta_min = lr * 0.01 防最后几 epoch lr→0 后模型仍受 dropout/aug noise 影响但学不动。
    # Run 8/11 上观察到 cosine→0 让 final epoch acc 比 peak 低 3-4pp。
    eta_min = lr * 0.01
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_epochs, eta_min=eta_min
    ) if use_cosine else None
    print(f"Optimizer: AdamW(lr={lr}, weight_decay={weight_decay})  "
          f"cosine_schedule={use_cosine} (eta_min={eta_min:.0e})  augment={use_augment}")
    print(f"Speed: cudnn.benchmark=True  AMP={use_amp} (bf16)  "
          f"num_workers={n_workers}  eval_every={eval_every} epochs\n")

    initial_logits = {
        "input":  copy.deepcopy(model.temporal.input_layer.time_logits.data.cpu()),
        "hidden": copy.deepcopy(model.temporal.hidden_layer.time_logits.data.cpu()),
    }

    best_test_acc = 0.0
    amp_ctx = lambda: torch.amp.autocast(device.type, dtype=torch.bfloat16,
                                         enabled=(use_amp and device.type == "cuda"))
    for epoch in range(n_epochs):
        model.train()
        train_correct, train_total = 0, 0
        t0 = time.time()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{n_epochs}")
        for x, y in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if use_augment:
                x = video_augment_train(x, h=resolution, w=resolution, c=in_channels)
            with amp_ctx():
                logits = model(x)
                loss = F.cross_entropy(logits, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_correct += (logits.argmax(1) == y).sum().item()
            train_total   += y.size(0)
            pbar.set_postfix(loss=f"{loss.item():.3f}",
                             acc=f"{train_correct/train_total:.3f}")
        if scheduler is not None:
            scheduler.step()
        elapsed = time.time() - t0
        cur_lr = optimizer.param_groups[0]["lr"]

        # Eval 频率控制：每 eval_every 个 epoch + 最后一个
        do_eval = ((epoch + 1) % eval_every == 0) or (epoch == n_epochs - 1)
        if do_eval:
            ev = evaluate(model, test_loader, device, "test", use_amp=use_amp)
            best_test_acc = max(best_test_acc, ev["accuracy"])
            print(f"  [epoch {epoch+1}] {elapsed:.1f}s  lr={cur_lr:.2e}  "
                  f"train_acc={train_correct/train_total:.4f}  test_acc={ev['accuracy']:.4f}")
        else:
            print(f"  [epoch {epoch+1}] {elapsed:.1f}s  lr={cur_lr:.2e}  "
                  f"train_acc={train_correct/train_total:.4f}  (eval skipped)")

        for nm in ("input", "hidden"):
            ch = (getattr(model.temporal, f"{nm}_layer").time_logits.data.cpu()
                  - initial_logits[nm]).abs().mean().item()
            print(f"    {nm:>6} time_logits drift: {ch:.4f}")

    # ============================================================
    # 训后诊断
    # ============================================================
    print("\n" + "=" * 78)
    print("=== Post-training diagnostics ===")
    print("=" * 78)
    motion = evaluate(model, test_loader, device, "Motion", use_amp=use_amp)
    static = evaluate(model, test_loader, device, "Static",
                      lambda x: make_static_clip(x, source_idx=0), use_amp=use_amp)
    blank  = evaluate(model, test_loader, device, "Blank", make_blank_clip,
                      use_amp=use_amp)

    print(f"\nMotion acc = {motion['accuracy']:.4f}")
    print(f"BEST test_acc over training: {best_test_acc:.4f}\n")

    print(f"{'Cond':<8} {'Acc':>7}  "
          f"{'In_avg':>7} {'In_inst':>8} {'In_short':>8} {'In_long':>8}  "
          f"{'Hi_avg':>7} {'Hi_inst':>8} {'Hi_short':>8} {'Hi_long':>8}")
    for cond, ev in [("motion", motion), ("static", static), ("blank", blank)]:
        i = ev["input"]; h = ev["hidden"]
        print(f"{cond:<8} {ev['accuracy']:>7.4f}  "
              f"{i['avg_active']:>7.4f} {i['tier_active']['instant']:>8.4f} "
              f"{i['tier_active']['short']:>8.4f} {i['tier_active']['long']:>8.4f}  "
              f"{h['avg_active']:>7.4f} {h['tier_active']['instant']:>8.4f} "
              f"{h['tier_active']['short']:>8.4f} {h['tier_active']['long']:>8.4f}")

    return model


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",        type=int,   default=20,
                   help="UCF101 默认 20（B=16 cudnn.benchmark 后 ~6 min/epoch × 20 ≈ 2h）")
    p.add_argument("--batch_size",    type=int,   default=16,
                   help="UCF101 默认 16（B=8 慢一倍）。peak ~2GB on 8GB GPU 安全")
    p.add_argument("--lr",            type=float, default=1e-3)
    p.add_argument("--frontend_out_dim", type=int, default=128)
    p.add_argument("--hidden_dim",    type=int,   default=128)
    p.add_argument("--T",             type=int,   default=64)
    p.add_argument("--resolution",    type=int,   default=64)
    p.add_argument("--in_channels",   type=int,   default=3)
    p.add_argument("--quantize_frontend", action="store_true", default=True,
                   help="Always 1.58-bit BitLinear in this ablation; flag kept for symmetry")
    p.add_argument("--weight_decay",  type=float, default=1e-4)
    p.add_argument("--no_cosine",     action="store_true")
    p.add_argument("--no_augment",    action="store_true")
    p.add_argument("--share_scheme",  type=str, default="per_weight",
                   choices=["per_weight", "per_neuron"])
    p.add_argument("--learnable_threshold", action="store_true")
    p.add_argument("--dropout",       type=float, default=0.0)
    p.add_argument("--no_amp",        action="store_true",
                   help="关闭 bf16 AMP（默认开）")
    p.add_argument("--eval_every",    type=int, default=2,
                   help="每 N 个 epoch eval 一次（最后 epoch 强制 eval）")
    p.add_argument("--num_workers",   type=int, default=4)
    p.add_argument("--seed",          type=int, default=0,
                   help="random seed for multi-seed runs")
    p.add_argument("--use_optim_compile", action="store_true",
                   help="wrap model with torch.compile (optim/ Tier 2). "
                        "~5× speedup over Tier 1 alone after first-epoch compile cost (~4 min). "
                        "Recommended for runs ≥ 20 epochs; numerical drift verified < 2pp.")
    args = p.parse_args()
    model = train(
        n_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        use_cosine=not args.no_cosine,
        use_augment=not args.no_augment,
        frontend_out_dim=args.frontend_out_dim,
        hidden_dim=args.hidden_dim,
        T=args.T,
        resolution=args.resolution,
        in_channels=args.in_channels,
        quantize_frontend=args.quantize_frontend,
        share_scheme=args.share_scheme,
        learnable_threshold=args.learnable_threshold,
        dropout=args.dropout,
        use_amp=not args.no_amp,
        eval_every=args.eval_every,
        num_workers=args.num_workers,
        seed=args.seed,
        use_optim_compile=args.use_optim_compile,
    )
