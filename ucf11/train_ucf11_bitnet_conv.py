"""
Pure BitNet + Conv frontend on UCF11 — V2 Run 5 的对照 baseline。

和 V2 Run 5 (train_ucf11_v2_conv.py) 同一切：
  - 同 dataset (UCF11 RGB 64×64 T=128 group-split)
  - 同 ConvFrontend (1.58-bit when --quantize_conv)
  - 同 hyperparams (B=8, lr=1e-3, 30 epoch, AdamW)

**唯一差别**：temporal 部分换成 BitNetMLP（无 time_bit / 无 trigger / 无不应期，
每权重每帧都激活）。

用途：在 UCF11 上隔离 time_bit 的 acc 贡献。
"""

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
    BinarizeSTE, ConvFrontend,
    make_static_clip, make_blank_clip, video_augment_train,
)
from ucf11_dataset import UCF11ActionDataset, UCF11_CLASSES


# ============================================================
# BitLinear / BitNetMLP（自包含，和 train_kth_bitnet_conv.py 同款）
# ============================================================
class BitLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.1)
        self.bias   = nn.Parameter(torch.zeros(out_features))

    def forward(self, x):
        w_q = BinarizeSTE.apply(self.weight)
        return F.linear(x, w_q, self.bias)


class BitNetMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int):
        super().__init__()
        self.input_dim   = input_dim
        self.hidden_dim  = hidden_dim
        self.input_layer  = BitLinear(input_dim,  hidden_dim)
        self.hidden_layer = BitLinear(hidden_dim, hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        # x: [B, T, F]
        B, T, F_dim = x.shape
        device = x.device
        h_total = torch.zeros(B, self.hidden_dim, device=device)
        for t in range(T):
            a = F.relu(self.input_layer(x[:, t]))
            a = F.relu(self.hidden_layer(a))
            h_total = h_total + a
        return self.output_layer(h_total / T)


# ============================================================
# Composite: ConvFrontend → BitNetMLP（含 quantize_conv 支持）
# ============================================================
class BitNetWithConv(nn.Module):
    def __init__(self, num_classes: int,
                 conv_out_dim: int = 128, hidden_dim: int = 128,
                 spatial_h: int = 64, spatial_w: int = 64,
                 in_channels: int = 3,
                 quantize_conv: bool = False,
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
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        self.temporal = BitNetMLP(
            input_dim=conv_out_dim, hidden_dim=hidden_dim, num_classes=num_classes,
        )

    def forward(self, x):
        B, T, F_dim = x.shape
        x_grid = x.view(B * T, self.in_channels, self.spatial_h, self.spatial_w)
        feats  = self.frontend(x_grid)
        feats  = self.dropout(feats)
        feats  = feats.view(B, T, -1)
        return self.temporal(feats)


# ============================================================
# 评估
# ============================================================
def evaluate(model, loader, device, transform_fn=None):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if transform_fn is not None:
                x = transform_fn(x)
            logits = model(x)
            correct += (logits.argmax(1) == y).sum().item()
            total   += y.size(0)
    return correct / total


# ============================================================
# 训练
# ============================================================
def train(n_epochs=30, batch_size=8, lr=1e-3,
          weight_decay=1e-4, use_cosine=True, use_augment=True,
          conv_out_dim=128, hidden_dim=128,
          T=128, resolution=64, in_channels=3,
          quantize_conv=False, dropout=0.0, seed=0):
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  {torch.cuda.get_device_name(0)}  "
              f"VRAM={torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")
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

    model = BitNetWithConv(
        num_classes=len(UCF11_CLASSES),
        conv_out_dim=conv_out_dim, hidden_dim=hidden_dim,
        spatial_h=resolution, spatial_w=resolution,
        in_channels=in_channels, quantize_conv=quantize_conv,
        dropout=dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    n_frontend = sum(p.numel() for p in model.frontend.parameters())
    n_temporal = sum(p.numel() for p in model.temporal.parameters())
    qc_str = "1.58-bit (quantized)" if quantize_conv else "FP32"
    print(f"Model: BitNetWithConv (conv {conv_out_dim} [{qc_str}] → temporal {hidden_dim} → {len(UCF11_CLASSES)})")
    print(f"  total params:    {n_params:>9,}")
    print(f"  frontend params: {n_frontend:>9,}")
    print(f"  temporal params: {n_temporal:>9,}")
    print()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs) \
                if use_cosine else None
    print(f"Optimizer: AdamW(lr={lr}, weight_decay={weight_decay})  "
          f"cosine_schedule={use_cosine}  augment={use_augment}\n")

    best_test_acc = 0.0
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
        test_acc = evaluate(model, test_loader, device)
        best_test_acc = max(best_test_acc, test_acc)
        cur_lr = optimizer.param_groups[0]["lr"]
        print(f"  [epoch {epoch+1}] {elapsed:.1f}s  lr={cur_lr:.2e}  "
              f"train_acc={train_correct/train_total:.4f}  test_acc={test_acc:.4f}")

    # ============================================================
    # 训后对照
    # ============================================================
    print("\n" + "=" * 78)
    print("=== Post-training: contrast on motion / static / blank ===")
    print("=" * 78)
    motion_acc = evaluate(model, test_loader, device)
    static_acc = evaluate(model, test_loader, device,
                          lambda x: make_static_clip(x, source_idx=0))
    blank_acc  = evaluate(model, test_loader, device, make_blank_clip)
    print(f"\n  motion acc = {motion_acc:.4f}")
    print(f"  static acc = {static_acc:.4f}")
    print(f"  blank  acc = {blank_acc:.4f}")
    print(f"\n  BEST test_acc over training: {best_test_acc:.4f}")

    return model


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",        type=int,   default=30)
    p.add_argument("--batch_size",    type=int,   default=8,
                   help="UCF11 默认 8（B=16 在 8GB VRAM 上偏紧）")
    p.add_argument("--lr",            type=float, default=1e-3)
    p.add_argument("--conv_out_dim",  type=int,   default=128)
    p.add_argument("--hidden_dim",    type=int,   default=128)
    p.add_argument("--T",             type=int,   default=128)
    p.add_argument("--resolution",    type=int,   default=64)
    p.add_argument("--in_channels",   type=int,   default=3)
    p.add_argument("--quantize_conv", action="store_true",
                   help="把 ConvFrontend 也量化到 1.58-bit（端到端 1.58-bit）")
    p.add_argument("--weight_decay",  type=float, default=1e-4)
    p.add_argument("--no_cosine",     action="store_true", help="关掉 Cosine LR schedule")
    p.add_argument("--no_augment",    action="store_true", help="关掉 HFlip + ColorJitter")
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
        dropout=args.dropout,
    )
