# TimeBit

Code release for the paper *TimeBit: Dual-Axis Quantization of Weight Value
and Temporal Participation for Video Recognition* (TMLR submission).

TimeBit is an end-to-end 1.58-bit video recognition pipeline that adds a
**time-axis** weight quantization complementary to BitNet's value-axis ternary
quantization. Each weight selects one of three discrete temporal scales
(instant / short / long, anchored to 33 ms / 200 ms / 1 s at 30 fps) via STE
on learnable tier logits, governing a trigger-and-persist state machine that
activates the weight only within its tier-specific window.

This repository contains:
- The architecture (`timebit_model_video.py`): `TriggeredTimeBitLinear`,
  `BitConv2d`, `BitLinear`, `BinarizeSTE`, the per-weight tier logic, and the
  trigger-and-persist state machine.
- Per-dataset training scripts for **KTH**, **UCF11**, **UCF101**, and
  **HMDB51**, including all four baselines (TimeBit, Pure BitNet, CNN+LSTM,
  ConvLSTM) at matched parameter budget.
- The inference latency benchmark (`scripts/inference_benchmark.py`).
- The figure-generation script (`scripts/make_paper_figures.py`).

---

## Scope of this code release

This repository reproduces the **storage-matched from-scratch experiments**
from the paper:

| What's here | Paper section |
|---|---|
| Four-baseline accuracy table (TimeBit / Pure BitNet / CNN+LSTM / ConvLSTM) | §4.2 (Table 1, top block) |
| Cross-dataset active-fraction saving (motion vs. static) | §4.3 (Table 2) |
| Mechanism stability across 3 seeds | §4.4 |
| Frontend-necessity ablation (Conv vs. flatten BitLinear) | §8.1 (Table 3) |
| Learnable trigger threshold ablation | §8.2 (Table 4) |
| Inference latency benchmark | §4.6 |

The following paper experiments require code not yet in this release; they
will be included in a follow-up release alongside the v3 paper revision:

- **Pretrained-frontend lift** (§4.5, Contribution 2): TimeBit head on top of
  a frozen ImageNet-pretrained ResNet-18 frontend, lifting UCF101 to
  $61.28 \pm 0.40\%$ and HMDB51 to $29.08 \pm 0.50\%$.
- **FP8 / NVFP4 activation-axis quantization** (Appendix F): KTH 4-cell
  ablation and UCF101 / HMDB51 multi-seed confirmation.
- **3D CNN reference baseline** (§4.2, Table 1 bottom block).
- **Tier-hyperparameter sweep** (Appendix A) on KTH.
- **BitNet b1.58 recipe transfer** (Appendix B) on KTH.
- **ViT diagnostic** (Appendix C).

---

## Setup

```bash
pip install -r requirements.txt
```

Tested on Python 3.11 + PyTorch 2.4 + CUDA 12.1 on a single NVIDIA RTX 5070
Laptop GPU (8.5 GB VRAM). All experiments fit on a single consumer GPU.

For `torch.compile` on Windows, an MSVC build environment is required (see
the per-platform notes in PyTorch documentation). On Linux this is not needed.

---

## Datasets

We do **not** redistribute the datasets. Download from official sources:

| Dataset | Source |
|---|---|
| KTH     | <https://www.csc.kth.se/cvap/actions/> |
| UCF11   | <https://www.crcv.ucf.edu/data/UCF_YouTube_Action.php> |
| UCF101  | <https://www.crcv.ucf.edu/data/UCF101.php> |
| HMDB51  | <https://serre-lab.clps.brown.edu/resource/hmdb-a-large-human-motion-database/> |

After download, extract each dataset into `data/<dataset_name>/` (e.g.,
`data/UCF-101/UCF-101/<class>/<video>.avi`). The dataset modules
(`<dataset>/<dataset>_dataset.py`) auto-build a uint8 cache on first use.

---

## Reproducing the storage-matched UCF101 result

The headline UCF101 multi-seed result (3 seeds, 240 KB end-to-end 1.58-bit
model, $30.20 \pm 1.71\%$ best test accuracy, $25.97 \pm 0.75\%$ relative
motion-vs-static saving on the hidden layer) is reproduced with:

```bash
# From the repo root
for SEED in 0 1 2; do
    python ucf101/train_ucf101_v2_conv.py \
        --epochs 20 --batch_size 16 --seed $SEED --use_optim_compile \
        --quantize_conv \
        2>&1 | tee ucf101/logs/ucf101_v2_conv_seed${SEED}.log
done
```

Per-seed wall-clock: ~50 minutes on RTX 5070 Laptop (first seed includes
~5 min `torch.compile` warmup; subsequent seeds amortize the Inductor cache).

The other three baselines on UCF101:

```bash
python ucf101/train_ucf101_bitnet_conv.py --epochs 20 --batch_size 16 --seed 0 --use_optim_compile
python ucf101/train_ucf101_cnnlstm.py     --epochs 20 --batch_size 16 --seed 0 --use_optim_compile
python ucf101/train_ucf101_convlstm.py    --epochs 20 --batch_size 16 --seed 0 --use_optim_compile
```

HMDB51 follows the same pattern under `hmdb51/`. Per-seed wall-clock on HMDB51
is ~22 minutes.

---

## Reproducing the ablations

**Frontend necessity** (replace BitConv2d with a single BitLinear):

```bash
python ucf101/train_ucf101_v2_linear.py --epochs 20 --batch_size 16 --seed 0 --use_optim_compile
```

**Learnable trigger threshold** (per-output-neuron learned $\tau$):

```bash
python ucf101/train_ucf101_v2_conv.py \
    --epochs 20 --batch_size 16 --seed 0 --use_optim_compile \
    --quantize_conv --learnable_threshold
```

**Per-weight vs. per-neuron tier sharing** (UCF11):

```bash
# Per-weight default (Contribution 4 baseline)
python ucf11/train_ucf11_v2_conv.py --epochs 30 --batch_size 16 --seed 0 --use_optim_compile --quantize_conv

# Per-neuron variant (loses 11 pp single-seed)
python ucf11/train_ucf11_v2_conv.py --epochs 30 --batch_size 16 --seed 0 --use_optim_compile --quantize_conv --per_neuron_tier
```

---

## Inference latency benchmark

Reproduces the latency table reported in the paper (single-batch latency at
$B = 16$, $T = 64$ on RTX 5070 Laptop, bf16 autocast):

```bash
python scripts/inference_benchmark.py
# Or, if you don't have torch.compile available:
python scripts/inference_benchmark.py --no_compile_combos
```

Outputs a markdown table to stdout and writes per-combo numbers to
`scripts/inference_benchmark_results.csv`.

---

## Regenerating the paper figures

After the multi-seed runs above produce log files under each dataset's
`logs/` directory:

```bash
python scripts/make_paper_figures.py
```

Writes seven figures (Fig 1–7 in the paper) as both PDF (LaTeX inclusion)
and PNG (preview) into `figures/`.

---

## Repository layout

```
timebit/
├── timebit_model_video.py     # core architecture (TriggeredTimeBitLinear, BitConv2d, etc.)
├── optim/timebit_compile.py   # torch.compile wrapper used by the training scripts
├── ucf101/                    # UCF101 training scripts (4 baselines + 1 ablation)
├── hmdb51/                    # HMDB51 training scripts (4 baselines)
├── ucf11/                     # UCF11 training scripts (per-neuron ablation)
├── kth/                       # KTH training scripts (mechanism-validation experiments)
└── scripts/                   # inference benchmark + figure generator
```

---

## Citation

```bibtex
% (BibTeX entry will be added after acceptance)
```

## License

Apache 2.0 (see `LICENSE`).
