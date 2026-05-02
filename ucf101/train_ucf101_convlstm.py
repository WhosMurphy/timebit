"""
ConvLSTM (Shi et al. 2015) FP32 baseline on UCF101.

第三方对照：FP32 + 有时序（LSTM gates）+ **有空间结构**（ConvLSTMCell 维护
[B, ch, H, W] 隐状态，比 CNN+LSTM 把 spatial 折叠成向量更接近 V2）。

和 V2 的差别：
  - **没有量化**（FP32 全精度）       → 存储约 ~1 MB
  - **有空间结构**（ConvLSTM cell）    → spatial state, 比 CNN+LSTM 更"video-aware"
  - **有时序但无 trigger / 无不应期** → 每帧每权重都激活，无算力优势

故事线：
  V2 (1.58-bit + time_bit + 状态机)  vs  Pure BitNet (1.58-bit + flatten)
  vs  CNN+LSTM (FP32 + flat LSTM)    vs  ConvLSTM (FP32 + spatial state)
"""

import time

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

torch.backends.cudnn.benchmark = True

from timebit_model_video import make_static_clip, make_blank_clip, video_augment_train
from ucf101_dataset import UCF101ActionDataset, UCF101_CLASSES


# ============================================================
# ConvLSTMCell (Shi et al. 2015) — 同 KTH 版本，只是 in_channels 现在可参数化
# ============================================================
class ConvLSTMCell(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, kernel_size: int = 3):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels + hidden_channels,
            4 * hidden_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=True,
        )
        # forget gate bias = 1.0：标准 LSTM 训练 trick
        with torch.no_grad():
            self.conv.bias[hidden_channels:2 * hidden_channels].fill_(1.0)

    def forward(self, x, h, c):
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


class ConvLSTMNet(nn.Module):
    def __init__(self, num_classes: int,
                 hidden1: int = 32, hidden2: int = 64,
                 spatial_h: int = 64, spatial_w: int = 64,
                 in_channels: int = 3):
        super().__init__()
        self.spatial_h = spatial_h
        self.spatial_w = spatial_w
        self.in_channels = in_channels
        self.hidden1 = hidden1
        self.hidden2 = hidden2

        self.lstm1 = ConvLSTMCell(in_channels, hidden1, kernel_size=3)
        self.pool  = nn.MaxPool2d(2)
        self.lstm2 = ConvLSTMCell(hidden1, hidden2, kernel_size=3)
        self.classifier = nn.Linear(hidden2, num_classes)

    def forward(self, x):
        """x: [B, T, F]，F = in_channels * spatial_h * spatial_w (flatten)"""
        if x.dim() != 3:
            raise ValueError(f"expected [B, T, F], got {tuple(x.shape)}")
        B, T, F_dim = x.shape
        H, W, C = self.spatial_h, self.spatial_w, self.in_channels
        if F_dim != C * H * W:
            raise ValueError(f"F={F_dim} != C*H*W={C*H*W}")
        x = x.view(B, T, C, H, W)
        device = x.device

        h1 = torch.zeros(B, self.hidden1, H, W, device=device, dtype=x.dtype)
        c1 = torch.zeros_like(h1)
        h2 = torch.zeros(B, self.hidden2, H // 2, W // 2, device=device, dtype=x.dtype)
        c2 = torch.zeros_like(h2)

        for t in range(T):
            frame = x[:, t]
            h1, c1 = self.lstm1(frame, h1, c1)
            h1_pool = self.pool(h1)
            h2, c2 = self.lstm2(h1_pool, h2, c2)

        h2_pooled = h2.mean(dim=[2, 3])
        return self.classifier(h2_pooled)


# ============================================================
# 评估
# ============================================================
def evaluate(model, loader, device, transform_fn=None, use_amp=True):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if transform_fn is not None:
                x = transform_fn(x)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16,
                                    enabled=(use_amp and device.type == "cuda")):
                logits = model(x)
            correct += (logits.argmax(1) == y).sum().item()
            total   += y.size(0)
    return correct / total


# ============================================================
# 训练
# ============================================================
def train(n_epochs=20, batch_size=16, lr=5e-4, weight_decay=1e-4,
          use_cosine=True, use_augment=True,
          hidden1=32, hidden2=64,
          T=64, resolution=64, in_channels=3,
          use_amp=True, eval_every=2, num_workers=4,
          seed=0, use_optim_compile=False):
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  {torch.cuda.get_device_name(0)}  "
              f"VRAM={torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")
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

    model = ConvLSTMNet(
        num_classes=len(UCF101_CLASSES),
        hidden1=hidden1, hidden2=hidden2,
        spatial_h=resolution, spatial_w=resolution,
        in_channels=in_channels,
    ).to(device)

    if use_optim_compile:
        # Same wrapper as other baselines (mode=default)
        from optim.timebit_compile import wrap_with_compile
        model = wrap_with_compile(model)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: ConvLSTMNet (FP32; in_channels={in_channels} → {hidden1} → pool → {hidden2}) "
          f"→ Linear({hidden2}, {len(UCF101_CLASSES)})")
    print(f"  total params: {n_params:,}  (~{n_params*4/1024:.1f} KB FP32)")
    print()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    eta_min = lr * 0.01
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_epochs, eta_min=eta_min
    ) if use_cosine else None
    print(f"Optimizer: AdamW(lr={lr}, weight_decay={weight_decay})  "
          f"cosine_schedule={use_cosine} (eta_min={eta_min:.0e})  augment={use_augment}")
    print(f"Speed: cudnn.benchmark=True  AMP={use_amp} (bf16)  "
          f"num_workers={n_workers}  eval_every={eval_every} epochs\n")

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
            # ConvLSTM 易梯度爆炸 → 裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_correct += (logits.argmax(1) == y).sum().item()
            train_total   += y.size(0)
            pbar.set_postfix(loss=f"{loss.item():.3f}",
                             acc=f"{train_correct/train_total:.3f}")
        if scheduler is not None:
            scheduler.step()
        elapsed = time.time() - t0
        cur_lr = optimizer.param_groups[0]["lr"]

        do_eval = ((epoch + 1) % eval_every == 0) or (epoch == n_epochs - 1)
        if do_eval:
            test_acc = evaluate(model, test_loader, device, use_amp=use_amp)
            best_test_acc = max(best_test_acc, test_acc)
            print(f"  [epoch {epoch+1}] {elapsed:.1f}s  lr={cur_lr:.2e}  "
                  f"train_acc={train_correct/train_total:.4f}  test_acc={test_acc:.4f}")
        else:
            print(f"  [epoch {epoch+1}] {elapsed:.1f}s  lr={cur_lr:.2e}  "
                  f"train_acc={train_correct/train_total:.4f}  (eval skipped)")

    print("\n" + "=" * 78)
    print("=== Post-training: contrast on motion / static / blank ===")
    print("=" * 78)
    motion_acc = evaluate(model, test_loader, device, use_amp=use_amp)
    static_acc = evaluate(model, test_loader, device,
                          lambda x: make_static_clip(x, source_idx=0), use_amp=use_amp)
    blank_acc  = evaluate(model, test_loader, device, make_blank_clip, use_amp=use_amp)
    print(f"\n  motion acc = {motion_acc:.4f}")
    print(f"  static acc = {static_acc:.4f}")
    print(f"  blank  acc = {blank_acc:.4f}")
    print(f"\n  BEST test_acc over training: {best_test_acc:.4f}")
    return model


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",       type=int,   default=20)
    p.add_argument("--batch_size",   type=int,   default=16)
    p.add_argument("--lr",           type=float, default=5e-4,
                   help="ConvLSTM 默认 5e-4（1e-3 不稳）")
    p.add_argument("--hidden1",      type=int,   default=32)
    p.add_argument("--hidden2",      type=int,   default=64)
    p.add_argument("--T",            type=int,   default=64)
    p.add_argument("--resolution",   type=int,   default=64)
    p.add_argument("--in_channels",  type=int,   default=3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--no_cosine",    action="store_true")
    p.add_argument("--no_augment",   action="store_true")
    p.add_argument("--no_amp",       action="store_true")
    p.add_argument("--eval_every",   type=int,   default=2)
    p.add_argument("--num_workers",  type=int,   default=4)
    p.add_argument("--seed",         type=int,   default=0)
    p.add_argument("--use_optim_compile", action="store_true",
                   help="wrap model with torch.compile (optim/ Tier 2)")
    args = p.parse_args()
    model = train(
        n_epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        weight_decay=args.weight_decay,
        use_cosine=not args.no_cosine, use_augment=not args.no_augment,
        hidden1=args.hidden1, hidden2=args.hidden2,
        T=args.T, resolution=args.resolution, in_channels=args.in_channels,
        use_amp=not args.no_amp, eval_every=args.eval_every,
        num_workers=args.num_workers, seed=args.seed,
        use_optim_compile=args.use_optim_compile,
    )
