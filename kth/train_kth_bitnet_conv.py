"""
Pure BitNet + Conv frontend on KTH (no time_bit, no trigger).

架构：
  [B, T, 1024] → reshape [B*T, 1, 32, 32] → ConvFrontend → [B*T, 128]
       → reshape [B, T, 128] → BitNetMLP (per-frame BitLinear + mean-pool) → [B, 6]

和 V2WithConv 共用同一个 ConvFrontend，**唯一差别**是 temporal 部分没 time_bit/不应期。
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

from timebit_model_video import BinarizeSTE, ConvFrontend, make_static_clip, make_blank_clip
from kth_dataset import download_kth, KTHActionDataset, KTH_CLASSES


# ============================================================
# BitLinear / BitNetMLP（和 train_kth_bitnet.py 一致；自包含好移植）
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
# Composite: ConvFrontend → BitNetMLP
# ============================================================
class BitNetWithConv(nn.Module):
    def __init__(self, num_classes: int,
                 conv_out_dim: int = 128, hidden_dim: int = 128,
                 spatial_h: int = 32, spatial_w: int = 32, in_channels: int = 1):
        super().__init__()
        self.spatial_h = spatial_h
        self.spatial_w = spatial_w
        self.in_channels = in_channels
        self.frontend = ConvFrontend(
            out_dim=conv_out_dim, in_channels=in_channels,
            input_h=spatial_h, input_w=spatial_w,
        )
        self.temporal = BitNetMLP(
            input_dim=conv_out_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
        )

    def forward(self, x):
        B, T, F_dim = x.shape
        x_grid = x.view(B * T, self.in_channels, self.spatial_h, self.spatial_w)
        feats  = self.frontend(x_grid)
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
def train(n_epochs=15, batch_size=16, lr=1e-3,
          conv_out_dim=128, hidden_dim=128,
          T=32, resolution=32, seed=0):
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  {torch.cuda.get_device_name(0)}  "
              f"VRAM={torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")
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

    model = BitNetWithConv(
        num_classes=len(KTH_CLASSES),
        conv_out_dim=conv_out_dim, hidden_dim=hidden_dim,
        spatial_h=resolution, spatial_w=resolution, in_channels=1,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    n_frontend = sum(p.numel() for p in model.frontend.parameters())
    n_temporal = sum(p.numel() for p in model.temporal.parameters())
    print(f"Model: BitNetWithConv (conv {conv_out_dim} → temporal {hidden_dim} → {len(KTH_CLASSES)})")
    print(f"  total params:    {n_params:>9,}")
    print(f"  frontend params: {n_frontend:>9,}")
    print(f"  temporal params: {n_temporal:>9,}")
    print()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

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
        test_acc = evaluate(model, test_loader, device)
        best_test_acc = max(best_test_acc, test_acc)
        print(f"  [epoch {epoch+1}] {elapsed:.1f}s  "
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
    p.add_argument("--epochs",       type=int,   default=15)
    p.add_argument("--batch_size",   type=int,   default=16)
    p.add_argument("--lr",           type=float, default=1e-3)
    p.add_argument("--conv_out_dim", type=int,   default=128)
    p.add_argument("--hidden_dim",   type=int,   default=128)
    p.add_argument("--T",            type=int,   default=32)
    p.add_argument("--resolution",   type=int,   default=32)
    args = p.parse_args()
    model = train(
        n_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        conv_out_dim=args.conv_out_dim,
        hidden_dim=args.hidden_dim,
        T=args.T,
        resolution=args.resolution,
    )
