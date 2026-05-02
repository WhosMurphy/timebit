"""Inference latency benchmark for paper's "limitations" section.

Measures dense `torch.bmm` / `nn.LSTM` / `ConvLSTM` forward latency for 8
(model, optim) combos:
  1. TimeBit V2  (Tier 1 only, no compile)
  2. TimeBit V2  (Tier 1 + torch.compile)
  3. BitNet+Conv (no compile)
  4. BitNet+Conv (torch.compile)
  5. CNN+LSTM    (no compile)
  6. CNN+LSTM    (torch.compile)
  7. ConvLSTM    (no compile)         ← added Day 6 evening for §6.5.2 completeness
  8. ConvLSTM    (torch.compile)

Per combo: ms/batch, FPS (frames/sec), peak VRAM (GB).

Usage:
  # Without MSVC env:
  python scripts/inference_benchmark.py --no_compile_combos
  # All 6 (need MSVC env loaded first — see optim/README.md):
  python scripts/inference_benchmark.py

Outputs:
  - Markdown table to stdout
  - CSV to scripts/inference_benchmark_results.csv

Notes:
  - Pre-Tier-1 "Day 4 eager" baseline is cited from training logs
    (~610 ms/batch on UCF101 V2), not measured here — the Tier 1 hoist
    is baked into the current code.
  - All combos use bf16 AMP, B=16, T=64, in_channels=3, resolution=64,
    matching paper's training setup.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ucf101"))

import torch
from train_ucf101_v2_conv import V2WithConv
from train_ucf101_bitnet_conv import BitNetWithConv
from train_ucf101_cnnlstm import CNNLSTM
from train_ucf101_convlstm import ConvLSTMNet
from optim.timebit_compile import wrap_with_compile
from timebit_model_video import CONFIG_VIDEO_30FPS

torch.backends.cudnn.benchmark = True


def make_v2():
    return V2WithConv(num_classes=101, conv_out_dim=128, hidden_dim=128,
                      spatial_h=64, spatial_w=64, in_channels=3,
                      time_config=CONFIG_VIDEO_30FPS,
                      use_delta_trigger=True, quantize_conv=True).cuda()

def make_bitnet():
    return BitNetWithConv(num_classes=101, conv_out_dim=128, hidden_dim=128,
                          spatial_h=64, spatial_w=64, in_channels=3,
                          quantize_conv=True).cuda()

def make_cnnlstm():
    return CNNLSTM(num_classes=101, conv_out_dim=128, hidden_dim=128,
                   spatial_h=64, spatial_w=64, in_channels=3,
                   num_lstm_layers=1).cuda()

def make_convlstm():
    return ConvLSTMNet(num_classes=101, hidden1=32, hidden2=64,
                       spatial_h=64, spatial_w=64, in_channels=3).cuda()


def benchmark(model, x, n_warmup=10, n_iter=50, label="model"):
    """Returns dict with ms_per_batch, fps, peak_vram_gb."""
    model.eval()
    print(f"  [{label}] warming up ({n_warmup} iter)...", flush=True)
    with torch.no_grad():
        for _ in range(n_warmup):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = model(x)
    torch.cuda.synchronize()

    print(f"  [{label}] timing ({n_iter} iter)...", flush=True)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.no_grad():
        for _ in range(n_iter):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = model(x)
    torch.cuda.synchronize()
    elapsed = time.time() - t0

    B, T, _ = x.shape
    return {
        "ms_per_batch": elapsed * 1000.0 / n_iter,
        "fps": (n_iter * B * T) / elapsed,
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--n_warmup", type=int, default=10)
    ap.add_argument("--n_iter", type=int, default=50)
    ap.add_argument("--no_compile_combos", action="store_true",
                    help="Skip torch.compile combos (use if MSVC env not set up).")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA not available")
        return

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Setup: B={args.batch_size}, T={args.T}, in_channels=3, resolution=64, bf16 AMP\n")

    # Synthetic input: same shape as training (random in [0, 1])
    x = torch.rand(args.batch_size, args.T, 3 * 64 * 64, device="cuda")

    combos = [
        ("V2 1.58-bit (Tier 1, no compile)",     make_v2,      False, "240 KB"),
        ("V2 1.58-bit (Tier 1 + compile)",       make_v2,      True,  "240 KB"),
        ("BitNet 1.58-bit (no compile)",         make_bitnet,  False, "217 KB"),
        ("BitNet 1.58-bit (compile)",            make_bitnet,  True,  "217 KB"),
        ("CNN+LSTM FP32 (no compile)",           make_cnnlstm, False, "4.6 MB"),
        ("CNN+LSTM FP32 (compile)",              make_cnnlstm, True,  "4.6 MB"),
        ("ConvLSTM FP32 (no compile)",           make_convlstm,False, "1.0 MB"),
        ("ConvLSTM FP32 (compile)",              make_convlstm,True,  "1.0 MB"),
    ]
    if args.no_compile_combos:
        combos = [c for c in combos if not c[2]]

    results = []
    for label, ctor, use_compile, storage in combos:
        print(f"\n=== {label} ===")
        torch.manual_seed(0)
        m = ctor()
        n_params = sum(p.numel() for p in m.parameters())
        if use_compile:
            m = wrap_with_compile(m)
        try:
            r = benchmark(m, x, n_warmup=args.n_warmup, n_iter=args.n_iter, label=label)
            r["label"] = label
            r["storage"] = storage
            r["params"] = n_params
            results.append(r)
            print(f"  → {r['ms_per_batch']:.1f} ms/batch  |  "
                  f"{r['fps']:.0f} FPS  |  peak {r['peak_vram_gb']:.2f} GB")
        except Exception as e:
            print(f"  FAILED: {type(e).__name__}: {e}")
            results.append({"label": label, "storage": storage, "params": n_params,
                            "ms_per_batch": None, "fps": None, "peak_vram_gb": None,
                            "error": str(e)})
        del m
        torch.cuda.empty_cache()

    # Markdown table
    print("\n" + "=" * 78)
    print("RESULTS (B={}, T={})".format(args.batch_size, args.T))
    print("=" * 78)
    print(f"\n| Model | Params | Storage | ms/batch | FPS | Peak VRAM |")
    print(f"|---|---|---|---|---|---|")
    for r in results:
        ms = f"{r['ms_per_batch']:.1f}" if r.get('ms_per_batch') is not None else "FAIL"
        fps = f"{r['fps']:.0f}" if r.get('fps') is not None else "—"
        vram = f"{r['peak_vram_gb']:.2f} GB" if r.get('peak_vram_gb') is not None else "—"
        print(f"| {r['label']} | {r['params']:,} | {r['storage']} | {ms} ms | {fps} | {vram} |")

    # Reference: naive V2 eager mode (Tier 1 hoist disabled), measured Day 6
    # via scripts/naive_v2_4ep_benchmark.py — corrects the Day 4 training-log
    # figure of 610 ms/batch (which was thermal-throttled).
    print(f"\n*Reference: naive V2 eager mode (no Tier 1 hoist) ≈ 195 ms/batch "
          f"verified Day 6 via scripts/naive_v2_4ep_benchmark.py. The Day 4 "
          f"training-log figure of 610 ms/batch was thermal-throttled.*")

    # Save CSV
    csv_path = Path(__file__).parent / "inference_benchmark_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["label", "params", "storage",
                                          "ms_per_batch", "fps", "peak_vram_gb",
                                          "error"])
        w.writeheader()
        for r in results:
            w.writerow({k: r.get(k, "") for k in w.fieldnames})
    print(f"\nCSV saved to: {csv_path}")


if __name__ == "__main__":
    main()
