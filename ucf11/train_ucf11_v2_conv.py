"""
V2 (TimeBit) + Conv frontend on UCF11 — B 系列升级版（RGB 64×64 T=128）。

和 KTH 版（train_kth_v2_conv.py）的差别：
  - dataset: UCF11ActionDataset（RGB, group-based split）
  - num_classes: 11
  - in_channels: 3 (RGB)
  - resolution: 64
  - T: 128
  - time_config: CONFIG_VIDEO_30FPS（真实 30fps 生理常数 (1,6,30)/(0,3,10)）

支持 `--quantize_conv` flag → 端到端 1.58-bit。

架构：
  [B, T, 12288] → reshape [B*T, 3, 64, 64] → ConvFrontend → [B*T, 128]
       → reshape [B, T, 128] → TriggeredTimeBitMLP → [B, 11]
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

from timebit_model_video import (
    CONFIG_VIDEO_30FPS,
    ConvFrontend,
    TriggeredTimeBitMLP,
    make_static_clip,
    make_blank_clip,
    video_augment_train,
)
from ucf11_dataset import UCF11ActionDataset, UCF11_CLASSES


# ============================================================
# Composite: ConvFrontend → TriggeredTimeBitMLP
# ============================================================
class V2WithConv(nn.Module):
    def __init__(self,
                 num_classes: int,
                 conv_out_dim: int = 128,
                 hidden_dim: int = 128,
                 spatial_h: int = 64, spatial_w: int = 64,
                 in_channels: int = 3,
                 time_config = CONFIG_VIDEO_30FPS,
                 use_delta_trigger: bool = True,
                 quantize_conv: bool = False,
                 share_scheme: str = "per_weight",
                 learnable_threshold: bool = False,
                 dropout: float = 0.0):
        super().__init__()
        self.spatial_h = spatial_h
        self.spatial_w = spatial_w
        self.in_channels = in_channels
        self.dropout_p = dropout
        self.frontend = ConvFrontend(
            out_dim=conv_out_dim, in_channels=in_channels,
            input_h=spatial_h, input_w=spatial_w,
            quantize=quantize_conv,
        )
        # Dropout 应用在 frontend 输出（spatial 特征）和 temporal MLP 之间
        # 注意：per-frame 独立 mask（不是 per-clip），训练时让模型对帧间噪声更鲁棒
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        self.temporal = TriggeredTimeBitMLP(
            input_dim=conv_out_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            time_config=time_config,
            use_delta_trigger=use_delta_trigger,
            share_scheme=share_scheme,
            learnable_threshold=learnable_threshold,
        )

    def forward(self, x: torch.Tensor, collect_stats: bool = False):
        B, T, F_dim = x.shape
        H, W, C = self.spatial_h, self.spatial_w, self.in_channels
        # x flatten 形状 [B, T, C*H*W] → reshape 给 Conv
        x_grid = x.view(B * T, C, H, W)
        feats = self.frontend(x_grid)                       # [B*T, conv_out_dim]
        feats = self.dropout(feats)                         # train 时生效，eval 时 = identity
        feats = feats.view(B, T, -1)                        # [B, T, conv_out_dim]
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
def evaluate(model, loader, device, condition_name="motion", transform_fn=None):
    model.eval()
    model.reset_all_stats()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if transform_fn is not None:
                x = transform_fn(x)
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
def train(n_epochs=30, batch_size=8, lr=1e-3,
          weight_decay=1e-4, use_cosine=True, use_augment=True,
          conv_out_dim=128, hidden_dim=128,
          T=128, resolution=64, in_channels=3,
          quantize_conv=False,
          share_scheme="per_weight", learnable_threshold=False,
          dropout=0.0,
          seed=0):
    # batch_size 默认 8：UCF11 RGB 64×64 T=128 单 batch 内存~3.5GB（B=16），
    # 在 5070 8GB VRAM 上太紧。B=8 用 ~1.8GB 留 6GB 余量。
    # 默认开 weight_decay + cosine LR + HFlip/ColorJitter（Run 7 配置）
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  {torch.cuda.get_device_name(0)}  "
              f"VRAM={torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")
    print(CONFIG_VIDEO_30FPS.summary())
    print()

    train_ds = UCF11ActionDataset("./data/UCF11", split="train", T=T,
                                  resolution=resolution, in_channels=in_channels,
                                  temporal_jitter=True)
    test_ds  = UCF11ActionDataset("./data/UCF11", split="test",  T=T,
                                  resolution=resolution, in_channels=in_channels,
                                  temporal_jitter=False)

    n_workers = 2 if device.type == "cuda" else 0
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=n_workers, pin_memory=(device.type == "cuda"))
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=n_workers, pin_memory=(device.type == "cuda"))

    model = V2WithConv(
        num_classes=len(UCF11_CLASSES),
        conv_out_dim=conv_out_dim,
        hidden_dim=hidden_dim,
        spatial_h=resolution, spatial_w=resolution,
        in_channels=in_channels,
        time_config=CONFIG_VIDEO_30FPS,
        use_delta_trigger=True,
        quantize_conv=quantize_conv,
        share_scheme=share_scheme,
        learnable_threshold=learnable_threshold,
        dropout=dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    n_frontend = sum(p.numel() for p in model.frontend.parameters())
    n_temporal = sum(p.numel() for p in model.temporal.parameters())
    n_time_logits = (model.temporal.input_layer.time_logits.numel() +
                     model.temporal.hidden_layer.time_logits.numel())
    qc_str = "1.58-bit (quantized)" if quantize_conv else "FP32"
    print(f"Model: V2WithConv (conv {conv_out_dim} [{qc_str}] → temporal {hidden_dim} → {len(UCF11_CLASSES)})")
    print(f"  share_scheme: {share_scheme}  learnable_threshold: {learnable_threshold}")
    print(f"  total params:     {n_params:>9,}")
    print(f"  frontend params:  {n_frontend:>9,}")
    print(f"  temporal params:  {n_temporal:>9,}")
    print(f"  └─ time_logits:   {n_time_logits:>9,}  ({n_time_logits/n_params*100:.1f}% of total)")
    print()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs) \
                if use_cosine else None
    print(f"Optimizer: AdamW(lr={lr}, weight_decay={weight_decay})  "
          f"cosine_schedule={use_cosine}  augment={use_augment}\n")

    initial_logits = {
        "input":  copy.deepcopy(model.temporal.input_layer.time_logits.data.cpu()),
        "hidden": copy.deepcopy(model.temporal.hidden_layer.time_logits.data.cpu()),
    }

    best_test_acc = 0.0
    for epoch in range(n_epochs):
        model.train()
        train_correct, train_total = 0, 0
        t0 = time.time()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{n_epochs}")
        for x, y in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            # 数据增强（仅训练）
            if use_augment:
                x = video_augment_train(x, h=resolution, w=resolution, c=in_channels)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_correct += (logits.argmax(1) == y).sum().item()
            train_total   += y.size(0)
            pbar.set_postfix(loss=f"{loss.item():.3f}",
                             acc=f"{train_correct/train_total:.3f}")
        if scheduler is not None:
            scheduler.step()
        elapsed = time.time() - t0
        ev = evaluate(model, test_loader, device, "test")
        best_test_acc = max(best_test_acc, ev["accuracy"])
        cur_lr = optimizer.param_groups[0]["lr"]
        print(f"  [epoch {epoch+1}] {elapsed:.1f}s  lr={cur_lr:.2e}  "
              f"train_acc={train_correct/train_total:.4f}  test_acc={ev['accuracy']:.4f}")
        print(f"    time_dist input :  {model.get_time_distribution()['input']}")
        print(f"    time_dist hidden:  {model.get_time_distribution()['hidden']}")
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
    motion = evaluate(model, test_loader, device, "Motion")
    static = evaluate(model, test_loader, device, "Static",
                      lambda x: make_static_clip(x, source_idx=0))
    blank  = evaluate(model, test_loader, device, "Blank", make_blank_clip)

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
    p.add_argument("--epochs",        type=int,   default=30)
    p.add_argument("--batch_size",    type=int,   default=8,
                   help="UCF11 默认 8（B=16 在 8GB VRAM 上 ~3.5GB peak 偏紧）")
    p.add_argument("--lr",            type=float, default=1e-3)
    p.add_argument("--conv_out_dim",  type=int,   default=128)
    p.add_argument("--hidden_dim",    type=int,   default=128)
    p.add_argument("--T",             type=int,   default=128)
    p.add_argument("--resolution",    type=int,   default=64)
    p.add_argument("--in_channels",   type=int,   default=3,
                   help="3=RGB (default), 1=grayscale")
    p.add_argument("--quantize_conv", action="store_true",
                   help="把 ConvFrontend 也量化到 1.58-bit（V2 端到端 1.58-bit）")
    p.add_argument("--weight_decay",  type=float, default=1e-4)
    p.add_argument("--no_cosine",     action="store_true", help="关掉 Cosine LR schedule")
    p.add_argument("--no_augment",    action="store_true", help="关掉 HFlip + ColorJitter")
    p.add_argument("--share_scheme",  type=str, default="per_weight",
                   choices=["per_weight", "per_neuron"],
                   help="time_bit 共享粒度：per_weight (默认，[out,in,3]) 或 per_neuron ([out,3])")
    p.add_argument("--learnable_threshold", action="store_true",
                   help="trigger threshold 改为 per-output-neuron 可学（带 STE）")
    p.add_argument("--dropout",       type=float, default=0.0,
                   help="dropout rate 应用在 frontend 输出和 temporal 之间（默认 0）")
    args = p.parse_args()
    model = train(
        n_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        use_cosine=not args.no_cosine,
        use_augment=not args.no_augment,
        conv_out_dim=args.conv_out_dim,
        hidden_dim=args.hidden_dim,
        T=args.T,
        resolution=args.resolution,
        in_channels=args.in_channels,
        quantize_conv=args.quantize_conv,
        share_scheme=args.share_scheme,
        learnable_threshold=args.learnable_threshold,
        dropout=args.dropout,
    )
