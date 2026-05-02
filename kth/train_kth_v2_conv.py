"""
V2 (TimeBit) + Conv frontend on KTH.

架构：
  [B, T, 1024] → reshape [B*T, 1, 32, 32] → ConvFrontend → [B*T, 128]
       → reshape [B, T, 128] → TriggeredTimeBitMLP → [B, 6]

ConvFrontend 给 V2 提供 spatial inductive bias（解决 flatten 丢空间结构的问题），
V2 时序部分仍是 1.58-bit + per-weight time_bit + delta-trigger。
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
    CONFIG_KTH_25FPS,
    ConvFrontend,
    TriggeredTimeBitMLP,
    make_static_clip,
    make_blank_clip,
)
from kth_dataset import download_kth, KTHActionDataset, KTH_CLASSES


# ============================================================
# Composite: ConvFrontend → TriggeredTimeBitMLP
# ============================================================
class V2WithConv(nn.Module):
    def __init__(self,
                 num_classes: int,
                 conv_out_dim: int = 128,
                 hidden_dim: int = 128,
                 spatial_h: int = 32, spatial_w: int = 32,
                 in_channels: int = 1,
                 time_config = CONFIG_KTH_25FPS,
                 use_delta_trigger: bool = True,
                 quantize_conv: bool = False):
        super().__init__()
        self.spatial_h = spatial_h
        self.spatial_w = spatial_w
        self.in_channels = in_channels
        self.frontend = ConvFrontend(
            out_dim=conv_out_dim, in_channels=in_channels,
            input_h=spatial_h, input_w=spatial_w,
            quantize=quantize_conv,
        )
        self.temporal = TriggeredTimeBitMLP(
            input_dim=conv_out_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            time_config=time_config,
            use_delta_trigger=use_delta_trigger,
        )

    def forward(self, x: torch.Tensor, collect_stats: bool = False):
        B, T, F_dim = x.shape
        H, W = self.spatial_h, self.spatial_w
        x_grid = x.view(B * T, self.in_channels, H, W)
        feats = self.frontend(x_grid)                       # [B*T, conv_out_dim]
        feats = feats.view(B, T, -1)                        # [B, T, conv_out_dim]
        return self.temporal(feats, collect_stats=collect_stats)

    # Forward stats methods so 评估可以照样调用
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
def train(n_epochs=15, batch_size=16, lr=1e-3,
          conv_out_dim=128, hidden_dim=128,
          T=32, resolution=32, seed=0, quantize_conv=False):
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  {torch.cuda.get_device_name(0)}  "
              f"VRAM={torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")
    print(CONFIG_KTH_25FPS.summary())
    print()

    download_kth("./data/kth")
    train_ds = KTHActionDataset("./data/kth", split="train", T=T, resolution=resolution,
                                temporal_jitter=True)
    test_ds  = KTHActionDataset("./data/kth", split="test",  T=T, resolution=resolution,
                                temporal_jitter=False)

    n_workers = 2 if device.type == "cuda" else 0
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=n_workers, pin_memory=(device.type == "cuda"))
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=n_workers, pin_memory=(device.type == "cuda"))

    model = V2WithConv(
        num_classes=len(KTH_CLASSES),
        conv_out_dim=conv_out_dim,
        hidden_dim=hidden_dim,
        spatial_h=resolution, spatial_w=resolution,
        in_channels=1,
        time_config=CONFIG_KTH_25FPS,
        use_delta_trigger=True,
        quantize_conv=quantize_conv,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    n_frontend = sum(p.numel() for p in model.frontend.parameters())
    n_temporal = sum(p.numel() for p in model.temporal.parameters())
    qc_str = "1.58-bit (quantized)" if quantize_conv else "FP32"
    print(f"Model: V2WithConv (conv {conv_out_dim} [{qc_str}] → temporal {hidden_dim} → {len(KTH_CLASSES)})")
    print(f"  total params:    {n_params:>9,}")
    print(f"  frontend params: {n_frontend:>9,}")
    print(f"  temporal params: {n_temporal:>9,}")
    print()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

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
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_correct += (logits.argmax(1) == y).sum().item()
            train_total   += y.size(0)
            pbar.set_postfix(loss=f"{loss.item():.3f}",
                             acc=f"{train_correct/train_total:.3f}")
        elapsed = time.time() - t0
        ev = evaluate(model, test_loader, device, "test")
        best_test_acc = max(best_test_acc, ev["accuracy"])
        print(f"  [epoch {epoch+1}] {elapsed:.1f}s  "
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
    p.add_argument("--epochs",        type=int,   default=15)
    p.add_argument("--batch_size",    type=int,   default=16)
    p.add_argument("--lr",            type=float, default=1e-3)
    p.add_argument("--conv_out_dim",  type=int,   default=128)
    p.add_argument("--hidden_dim",    type=int,   default=128)
    p.add_argument("--T",             type=int,   default=32)
    p.add_argument("--resolution",    type=int,   default=32)
    p.add_argument("--quantize_conv", action="store_true",
                   help="把 ConvFrontend 也量化到 1.58-bit（V2 端到端 1.58-bit）")
    args = p.parse_args()
    model = train(
        n_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        conv_out_dim=args.conv_out_dim,
        hidden_dim=args.hidden_dim,
        T=args.T,
        resolution=args.resolution,
        quantize_conv=args.quantize_conv,
    )
