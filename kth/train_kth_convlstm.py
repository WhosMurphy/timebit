"""
ConvLSTM (Shi et al. 2015) FP32 baseline on KTH.

第三方对照：FP32 + 有时序（LSTM gates）+ 有空间结构（Conv2d gates）。

和 V2 的差别：
  - **没有量化**（FP32 全精度）       → 存储更大
  - **有空间结构**（Conv 替代 flatten） → acc 上限更高
  - **有时序但无 trigger / 无不应期** → 每帧每权重都激活，无算力优势

故事线：
  V2 (1.58-bit + time_bit + flatten)  vs  Pure BitNet (1.58-bit + flatten)  vs  ConvLSTM (FP32 + Conv + LSTM)
  → V2 的 selling point：在 storage 和 active fraction 上同时压 ConvLSTM；acc 不强求超过它

架构（小型 2-layer ConvLSTM）：
  ConvLSTMCell(1 → 32 ch, 3×3, 32×32)
  → MaxPool 2×2 → ConvLSTMCell(32 → 64 ch, 3×3, 16×16)
  → 全局空间平均 → Linear(64 → 6)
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

from timebit_model_video import make_static_clip, make_blank_clip
from kth_dataset import download_kth, KTHActionDataset, KTH_CLASSES


# ============================================================
# ConvLSTMCell (Shi et al. 2015): 把 LSTM 门里的 FC 换成 Conv2d
# ============================================================
class ConvLSTMCell(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, kernel_size: int = 3):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        padding = kernel_size // 2
        # 一次输出 4 个门 (i, f, o, g)，沿 channel 维 chunk
        self.conv = nn.Conv2d(
            in_channels + hidden_channels,
            4 * hidden_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=True,
        )
        # forget gate bias = 1.0：标准 LSTM 训练 trick，让初始时倾向"记住"
        # （否则随机初始化下 forget gate ~0.5，cell state 会快速衰减为 0）
        with torch.no_grad():
            self.conv.bias[hidden_channels:2 * hidden_channels].fill_(1.0)

    def forward(self, x, h, c):
        # x: [B, in_ch, H, W]   h, c: [B, hid_ch, H, W]
        combined = torch.cat([x, h], dim=1)
        gates = self.conv(combined)
        i, f, o, g = torch.chunk(gates, 4, dim=1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)
        c = f * c + i * g
        h = o * torch.tanh(c)
        return h, c


# ============================================================
# 2-layer ConvLSTM model
# ============================================================
class ConvLSTMNet(nn.Module):
    def __init__(self, num_classes: int = 6,
                 hidden1: int = 32, hidden2: int = 64,
                 spatial_h: int = 32, spatial_w: int = 32):
        super().__init__()
        self.spatial_h = spatial_h
        self.spatial_w = spatial_w
        self.hidden1 = hidden1
        self.hidden2 = hidden2

        self.lstm1 = ConvLSTMCell(1, hidden1, kernel_size=3)
        self.pool  = nn.MaxPool2d(2)                                # 32x32 → 16x16
        self.lstm2 = ConvLSTMCell(hidden1, hidden2, kernel_size=3)
        self.classifier = nn.Linear(hidden2, num_classes)

    def forward(self, x):
        """x: [B, T, F]，F = spatial_h * spatial_w (灰度 flatten)"""
        if x.dim() != 3:
            raise ValueError(f"expected [B, T, F], got {tuple(x.shape)}")
        B, T, F_dim = x.shape
        H, W = self.spatial_h, self.spatial_w
        if F_dim != H * W:
            raise ValueError(f"F={F_dim} != H*W={H*W}")
        # reshape: [B, T, 1, H, W]
        x = x.view(B, T, 1, H, W)
        device = x.device

        h1 = torch.zeros(B, self.hidden1, H, W, device=device)
        c1 = torch.zeros_like(h1)
        h2 = torch.zeros(B, self.hidden2, H // 2, W // 2, device=device)
        c2 = torch.zeros_like(h2)

        for t in range(T):
            frame = x[:, t]                              # [B, 1, H, W]
            h1, c1 = self.lstm1(frame, h1, c1)
            h1_pool = self.pool(h1)                      # [B, hid1, H/2, W/2]
            h2, c2 = self.lstm2(h1_pool, h2, c2)

        # 全局空间平均 → 类别
        h2_pooled = h2.mean(dim=[2, 3])                  # [B, hid2]
        return self.classifier(h2_pooled)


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
def train(n_epochs=15, batch_size=16, lr=1e-3, hidden1=32, hidden2=64,
          T=32, resolution=32, seed=0):
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  {torch.cuda.get_device_name(0)}  "
              f"VRAM={torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")
    print()

    # 数据：和 V2 / BitNet 共用同一份 dataset (含 jitter)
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

    model = ConvLSTMNet(
        num_classes=len(KTH_CLASSES),
        hidden1=hidden1, hidden2=hidden2,
        spatial_h=resolution, spatial_w=resolution,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: ConvLSTMNet(1 → {hidden1} → pool → {hidden2}) → Linear({hidden2}, {len(KTH_CLASSES)})")
    print(f"  total params: {n_params:,}  (FP32 storage ~ {n_params*4/1024:.1f} KB)")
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
            # ConvLSTM 易梯度爆炸 → 裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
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
    print()
    print("ConvLSTM 是 FP32 全精度 + Conv 空间结构 + LSTM 时序。")
    print("和 V2 比，acc 上限高（有空间结构）但存储 / 算力都没省（FP32 + 全权重激活）。")

    return model


if __name__ == "__main__":
    # lr=5e-4：ConvLSTM 在 1e-3 下不稳（卡在随机水平），LSTM 标准 lr 一般 5e-4 ~ 1e-4
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",     type=int,   default=15)
    p.add_argument("--batch_size", type=int,   default=16)
    p.add_argument("--lr",         type=float, default=5e-4)
    p.add_argument("--hidden1",    type=int,   default=32)
    p.add_argument("--hidden2",    type=int,   default=64)
    p.add_argument("--T",          type=int,   default=32)
    p.add_argument("--resolution", type=int,   default=32)
    args = p.parse_args()
    model = train(
        n_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        hidden1=args.hidden1,
        hidden2=args.hidden2,
        T=args.T,
        resolution=args.resolution,
    )
