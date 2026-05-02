"""
Pure BitNet b1.58 baseline on KTH (no time_bit, no trigger, no refractory).

和 V2 的同构对照：
- 同样 1.58-bit 权重量化
- 同样 flatten + 2 层 MLP backbone
- 同样按帧 forward + mean-pool over T
- **唯一差别**：每个权重每帧都激活（无 active_mask 门控）

用途：隔离 "1.58-bit 量化" 和 "time_bit" 各自的贡献。
共享同一份训练 hyperparams、同一个 dataset (含 jitter)，结果直接可比。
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

from timebit_model_video import BinarizeSTE, make_static_clip, make_blank_clip
from kth_dataset import download_kth, KTHActionDataset, KTH_CLASSES


# ============================================================
# BitLinear: 1.58-bit weight，无 time_bit / state / trigger
# ============================================================
class BitLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.1)
        self.bias   = nn.Parameter(torch.zeros(out_features))

    def forward(self, x):
        w_q = BinarizeSTE.apply(self.weight)
        return F.linear(x, w_q, self.bias)


# ============================================================
# BitNetMLP: per-frame BitLinear + mean-pool over T
# ============================================================
class BitNetMLP(nn.Module):
    """同构 V2 的 backbone（input → ReLU → hidden → ReLU → mean-pool → output），
    但每个权重每帧都激活，没有 time_bit 门控。
    """
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int):
        super().__init__()
        self.input_dim   = input_dim
        self.hidden_dim  = hidden_dim
        self.num_classes = num_classes
        self.input_layer  = BitLinear(input_dim,  hidden_dim)
        self.hidden_layer = BitLinear(hidden_dim, hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor):
        if x.dim() != 3:
            raise ValueError(f"expected x of shape [B, T, F], got {tuple(x.shape)}")
        B, T, F_dim = x.shape
        if F_dim != self.input_dim:
            raise ValueError(f"input dim {F_dim} != configured {self.input_dim}")
        device = x.device

        h_total = torch.zeros(B, self.hidden_dim, device=device)
        for t in range(T):
            a = F.relu(self.input_layer(x[:, t]))
            a = F.relu(self.hidden_layer(a))
            h_total = h_total + a
        return self.output_layer(h_total / T)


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
def train(n_epochs=15, batch_size=16, lr=1e-3, hidden_dim=128,
          T=32, resolution=32, seed=0):
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  {torch.cuda.get_device_name(0)}  "
              f"VRAM={torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")
    print()

    # 数据：复用 V2 的 dataset（同 jitter 设置，公平）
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

    model = BitNetMLP(
        input_dim=resolution * resolution,
        hidden_dim=hidden_dim,
        num_classes=len(KTH_CLASSES),
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: BitNetMLP({resolution*resolution} -> {hidden_dim} -> {len(KTH_CLASSES)})")
    print(f"  total params: {n_params:,}")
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
    # 训后：motion / static / blank 三条件下 acc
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
    print("注意：BitNet 没有 time_bit/不应期，每个权重每帧都激活——")
    print("active fraction 永远 = 1.0，不会随 motion/static 变化。")
    print("和 V2 的对比要点是 *准确率* 和 *算力*（active fraction）。")

    return model


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",     type=int,   default=15)
    p.add_argument("--batch_size", type=int,   default=16)
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--hidden_dim", type=int,   default=128)
    p.add_argument("--T",          type=int,   default=32)
    p.add_argument("--resolution", type=int,   default=32)
    args = p.parse_args()
    model = train(
        n_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        T=args.T,
        resolution=args.resolution,
    )
