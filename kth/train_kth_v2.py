"""
V2 KTH Action：TriggeredTimeBitMLP on KTH 6-class action recognition.

数据：32×32 灰度，T=32 帧，subject-based split (1-20 / 21-25)。
模型：TriggeredTimeBitMLP(input_dim=1024, hidden=128, classes=6) + CONFIG_KTH_25FPS。
设备：CUDA 优先（5070 Laptop），fallback CPU。

跑：
    python train_kth_v2.py
首次执行会下载 KTH (~500MB) + 解压 + 解码缓存。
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
    TriggeredTimeBitMLP,
    make_static_clip,
    make_blank_clip,
)
from kth_dataset import (
    download_kth,
    KTHActionDataset,
    KTH_CLASSES,
)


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
# 主训练
# ============================================================
def train(n_epochs=15, batch_size=16, lr=1e-3, hidden_dim=128,
          T=32, resolution=32, seed=0):
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  {torch.cuda.get_device_name(0)}  "
              f"VRAM={torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")
    print(CONFIG_KTH_25FPS.summary())
    print()

    # 数据：训练用 temporal_jitter 做时间增强，测试 deterministic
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

    # 模型：use_delta_trigger=True → trigger 看帧间变化（event signal），不看绝对像素值
    model = TriggeredTimeBitMLP(
        input_dim=resolution * resolution,
        hidden_dim=hidden_dim,
        num_classes=len(KTH_CLASSES),
        time_config=CONFIG_KTH_25FPS,
        use_delta_trigger=True,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: TriggeredTimeBitMLP({resolution*resolution} -> {hidden_dim} -> {len(KTH_CLASSES)})")
    print(f"  total params: {n_params:,}")
    print()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    initial_logits = {
        "input":  copy.deepcopy(model.input_layer.time_logits.data.cpu()),
        "hidden": copy.deepcopy(model.hidden_layer.time_logits.data.cpu()),
    }

    # ============================================================
    # 训练循环
    # ============================================================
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
        eval_motion = evaluate(model, test_loader, device, "test")
        print(f"  [epoch {epoch+1}] {elapsed:.1f}s  "
              f"train_acc={train_correct/train_total:.4f}  "
              f"test_acc={eval_motion['accuracy']:.4f}")
        print(f"    time_dist input :  {model.get_time_distribution()['input']}")
        print(f"    time_dist hidden:  {model.get_time_distribution()['hidden']}")
        for nm in ("input", "hidden"):
            ch = (getattr(model, f"{nm}_layer").time_logits.data.cpu()
                  - initial_logits[nm]).abs().mean().item()
            print(f"    {nm:>6} time_logits drift: {ch:.4f}")

    # ============================================================
    # 训后诊断
    # ============================================================
    print("\n" + "=" * 78)
    print("=== Post-training diagnostics ===")
    print("=" * 78)

    eval_motion = evaluate(model, test_loader, device, "Motion")
    print(f"\nMotion (original) acc = {eval_motion['accuracy']:.4f}")
    for nm in ("input", "hidden"):
        s = eval_motion[nm]
        print(f"  {nm:>6}: avg_active={s['avg_active']:.4f}  "
              f"tier=[inst={s['tier_active']['instant']:.3f} "
              f"short={s['tier_active']['short']:.3f} "
              f"long={s['tier_active']['long']:.3f}]")

    # 对照实验：motion vs static (复制第 0 帧 32 次) vs blank
    static = evaluate(model, test_loader, device, "Static",
                      lambda x: make_static_clip(x, source_idx=0))
    blank  = evaluate(model, test_loader, device, "Blank", make_blank_clip)

    print(f"\n=== Contrast: motion / static / blank ===")
    print(f"{'Cond':<8} {'Acc':>7}  "
          f"{'In_avg':>7} {'In_inst':>8} {'In_short':>8} {'In_long':>8}  "
          f"{'Hi_avg':>7} {'Hi_inst':>8} {'Hi_short':>8} {'Hi_long':>8}")
    for cond, ev in [("motion", eval_motion), ("static", static), ("blank", blank)]:
        i = ev["input"]
        h = ev["hidden"]
        print(f"{cond:<8} {ev['accuracy']:>7.4f}  "
              f"{i['avg_active']:>7.4f} "
              f"{i['tier_active']['instant']:>8.4f} "
              f"{i['tier_active']['short']:>8.4f} "
              f"{i['tier_active']['long']:>8.4f}  "
              f"{h['avg_active']:>7.4f} "
              f"{h['tier_active']['instant']:>8.4f} "
              f"{h['tier_active']['short']:>8.4f} "
              f"{h['tier_active']['long']:>8.4f}")

    print("\n预期信号：static 列里 long 档 active 应低于 motion——不应期跳过冗余的核心证据。")
    print("如果 hidden 层规律不明显，先看 input 层（直接面对像素，信号最干净）。")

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
