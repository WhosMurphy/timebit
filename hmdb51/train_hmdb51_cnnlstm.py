"""
CNN+LSTM (FP32) baseline on HMDB51 — for cross-dataset FP32 reference.

设计意图：给 reviewer 一个非量化、经典 ANN temporal head 的参考点。
和 V2/BitNet 共用 ConvFrontend 架构（3→16→32→proj→128），但：
  - frontend 保持 FP32 (quantize=False)
  - temporal head = nn.LSTM(128→128, 1 layer) 替代 TimeBitMLP / BitNetMLP
  - 输出: 时间维 mean → Linear(128, 101)

存储估算：
  ConvFrontend FP32  ~1.05M × 4B = 4.2 MB
  LSTM(128, 128, 1)   ~132K × 4B = 0.5 MB
  Classifier         ~13K × 4B = 0.05 MB
  Total ≈ 4.8 MB  (vs V2 240 KB → ~20× 大)

训练 setup 完全沿用 train_ucf101_v2_conv.py（B=16, T=64, lr=1e-3, AdamW, cosine,
augment, eval_every=2, bf16 AMP），只换 model 和 optimizer 参数列表。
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

from timebit_model_video import (
    ConvFrontend, make_static_clip, make_blank_clip, video_augment_train,
)
from hmdb51_dataset import HMDB51ActionDataset, HMDB51_CLASSES


class CNNLSTM(nn.Module):
    def __init__(self, num_classes: int,
                 conv_out_dim: int = 128, hidden_dim: int = 128,
                 spatial_h: int = 64, spatial_w: int = 64,
                 in_channels: int = 3,
                 num_lstm_layers: int = 1):
        super().__init__()
        self.spatial_h = spatial_h
        self.spatial_w = spatial_w
        self.in_channels = in_channels
        self.frontend = ConvFrontend(
            out_dim=conv_out_dim, in_channels=in_channels,
            input_h=spatial_h, input_w=spatial_w,
            quantize=False,
        )
        self.lstm = nn.LSTM(
            input_size=conv_out_dim, hidden_size=hidden_dim,
            num_layers=num_lstm_layers, batch_first=True,
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        B, T, F_dim = x.shape
        x_grid = x.view(B * T, self.in_channels, self.spatial_h, self.spatial_w)
        feats = self.frontend(x_grid)
        feats = feats.view(B, T, -1)
        out, _ = self.lstm(feats)             # [B, T, hidden]
        pooled = out.mean(dim=1)              # mean over T
        return self.classifier(pooled)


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


def train(n_epochs=20, batch_size=16, lr=1e-3,
          weight_decay=1e-4, use_cosine=True, use_augment=True,
          conv_out_dim=128, hidden_dim=128, num_lstm_layers=1,
          T=64, resolution=64, in_channels=3,
          use_amp=True, eval_every=2, num_workers=4,
          seed=0,
          use_optim_compile=False):
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  {torch.cuda.get_device_name(0)}  "
              f"VRAM={torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")
    print()

    train_ds = HMDB51ActionDataset("./data/HMDB51", split="train", T=T,
                                   resolution=resolution, in_channels=in_channels,
                                   temporal_jitter=True)
    test_ds  = HMDB51ActionDataset("./data/HMDB51", split="test",  T=T,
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

    model = CNNLSTM(
        num_classes=len(HMDB51_CLASSES),
        conv_out_dim=conv_out_dim, hidden_dim=hidden_dim,
        spatial_h=resolution, spatial_w=resolution,
        in_channels=in_channels, num_lstm_layers=num_lstm_layers,
    ).to(device)

    if use_optim_compile:
        # optim/ Tier 2: torch.compile on CNN+LSTM (small win since CuDNN LSTM
        # is already fused; included for consistency across models in paper)
        from optim.timebit_compile import wrap_with_compile
        model = wrap_with_compile(model)

    n_params = sum(p.numel() for p in model.parameters())
    n_frontend = sum(p.numel() for p in model.frontend.parameters())
    n_lstm = sum(p.numel() for p in model.lstm.parameters())
    n_cls = sum(p.numel() for p in model.classifier.parameters())
    print(f"Model: CNN+LSTM (FP32; conv {conv_out_dim} → LSTM {hidden_dim}×{num_lstm_layers} → {len(HMDB51_CLASSES)})")
    print(f"  total params:    {n_params:>9,}  (~{n_params*4/1024:.1f} KB FP32)")
    print(f"  frontend params: {n_frontend:>9,}")
    print(f"  lstm params:     {n_lstm:>9,}")
    print(f"  classifier:      {n_cls:>9,}")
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
    p.add_argument("--epochs",          type=int,   default=20)
    p.add_argument("--batch_size",      type=int,   default=16)
    p.add_argument("--lr",              type=float, default=1e-3)
    p.add_argument("--conv_out_dim",    type=int,   default=128)
    p.add_argument("--hidden_dim",      type=int,   default=128)
    p.add_argument("--num_lstm_layers", type=int,   default=1)
    p.add_argument("--T",               type=int,   default=64)
    p.add_argument("--resolution",      type=int,   default=64)
    p.add_argument("--in_channels",     type=int,   default=3)
    p.add_argument("--weight_decay",    type=float, default=1e-4)
    p.add_argument("--no_cosine",       action="store_true")
    p.add_argument("--no_augment",      action="store_true")
    p.add_argument("--no_amp",          action="store_true")
    p.add_argument("--eval_every",      type=int, default=2)
    p.add_argument("--num_workers",     type=int, default=4)
    p.add_argument("--seed",            type=int, default=0)
    p.add_argument("--use_optim_compile", action="store_true",
                   help="wrap model with torch.compile (optim/ Tier 2)")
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
        num_lstm_layers=args.num_lstm_layers,
        T=args.T,
        resolution=args.resolution,
        in_channels=args.in_channels,
        seed=args.seed,
        use_amp=not args.no_amp,
        eval_every=args.eval_every,
        num_workers=args.num_workers,
        use_optim_compile=args.use_optim_compile,
    )
