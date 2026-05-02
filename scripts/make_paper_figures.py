"""Generate the paper figures from multi-seed UCF101+HMDB51 data + design specs.

Outputs to figures/ as both .pdf (for LaTeX inclusion) and .png (for preview).

Figures:
  Fig 1 — Architecture overview          [matplotlib draft; final = TikZ]
  Fig 2 — State machine + tier dynamics  [matplotlib draft; final = TikZ]
  Fig 3 — Accuracy bar chart (4 baselines x 2 datasets, mean +/- std error bars)
  Fig 4 — Mechanism stability (std(acc) vs std(saving), grouped by dataset)
  Fig 5 — Storage Pareto (storage on log x, acc on y, 4 baselines x 2 datasets)
  Fig 6 — Per-tier active fraction (motion/static/blank x instant/short/long)
  Fig 7 — Cross-dataset saving consistency (4 datasets, saving % with error bars)
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

# ---- Style: submission-quality, Times New Roman, no suptitles, pastel ----
plt.style.use("seaborn-v0_8-paper")
mpl.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 12,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "lines.linewidth": 2,
    # Submission-quality additions
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,        # editable text in PDF
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    # Error-bar caps explicit (seaborn-paper otherwise omits them)
    "errorbar.capsize": 5,
})

# Seaborn "pastel" palette (hardcoded hex values, avoids seaborn dependency)
# Order matches sns.color_palette("pastel"): blue, orange, green, pink/red,
# purple, brown, pink, gray, yellow, cyan.
_PASTEL = ["#a1c9f4", "#ffb482", "#8de5a1", "#ff9f9b", "#d0bbff",
           "#debb9b", "#fab0e4", "#cfcfcf", "#fffea3", "#b9f2f0"]
C_TIMEBIT   = _PASTEL[0]   # pastel blue   — TimeBit
C_BITNET    = _PASTEL[2]   # pastel green  — Pure BitNet
C_CNNLSTM   = _PASTEL[1]   # pastel orange — CNN+LSTM
C_CONVLSTM  = _PASTEL[4]   # pastel purple — ConvLSTM
C_ACC       = _PASTEL[0]   # pastel blue   — accuracy std bar
C_SAVING    = _PASTEL[1]   # pastel orange — saving std bar
C_KTH       = _PASTEL[7]   # pastel gray   — KTH single seed
C_UCF11     = _PASTEL[7]   # pastel gray   — UCF11 single seed


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png")
    print(f"  saved {name}.pdf + {name}.png")


# ============================================================
# Fig 1 — Architecture overview (matplotlib draft for TikZ port)
# ============================================================
def fig1_architecture():
    print("Fig 1: Architecture overview...")
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    # Bigger canvas, top-down vertical-ish flow with generous whitespace
    fig, ax = plt.subplots(figsize=(13.5, 5.5))
    ax.set_xlim(0, 135)
    ax.set_ylim(0, 50)
    ax.axis("off")

    C_QUANT     = "#D6E8F4"   # light blue   1.58-bit
    C_QUANT_ED  = "#0072B2"
    C_FP32      = "#EDEDED"   # light gray   FP32
    C_FP32_ED   = "#666666"
    C_TIME      = "#FBE0E0"   # light red    time-tier sticker
    C_TIME_ED   = "#C62828"

    def box(x, y, w, h, lines, color, edge, fontsize=9.5, title=None,
            title_size=10.5, lw=1.5):
        b = FancyBboxPatch((x, y), w, h,
                           boxstyle="round,pad=0.45,rounding_size=0.7",
                           linewidth=lw, edgecolor=edge, facecolor=color)
        ax.add_patch(b)
        # Title at top of box
        if title is not None:
            ax.text(x + w/2, y + h - 1.5, title, ha="center", va="top",
                    fontsize=title_size, weight="bold", color=edge)
            body_top = y + h - 4.0
        else:
            body_top = y + h - 1.5
        # Body lines
        line_h = 1.7
        for i, line in enumerate(lines):
            ax.text(x + w/2, body_top - i*line_h, line,
                    ha="center", va="top", fontsize=fontsize, color="#222")

    def arrow(x1, x2, y, label=None, label_above=True):
        a = FancyArrowPatch((x1, y), (x2, y), arrowstyle="->",
                            mutation_scale=18, color="#444", lw=1.4)
        ax.add_patch(a)
        if label:
            yoff = 1.5 if label_above else -2.4
            ax.text((x1 + x2)/2, y + yoff, label, ha="center",
                    va="bottom" if label_above else "top",
                    fontsize=8, color="#444")

    Y = 18  # vertical center of the flow

    # --- Box 1: Input ---
    box(1, Y - 7, 14, 14,
        ["[B, T, 3, H, W]", "T=64", "H=W=64"],
        C_FP32, C_FP32_ED, title="RGB clip", fontsize=9)
    arrow(15, 21, Y, label="x")

    # --- Box 2: ConvFrontend ---
    box(21, Y - 9.5, 30, 19,
        ["BitConv2d 3 -> 16",
         "BN, ReLU, MaxPool",
         "BitConv2d 16 -> 32",
         "BN, ReLU, MaxPool",
         "BitLinear 8192 -> 128"],
        C_QUANT, C_QUANT_ED, title="ConvFrontend (1.58-bit)",
        fontsize=9, title_size=10)
    arrow(51, 60, Y, label="features\n[B*T, 128]")

    # --- Box 3: Temporal block ---
    box(60, Y - 11, 38, 22,
        ["TriggeredTimeBitLinear (128 -> 128)",
         "ReLU",
         "TriggeredTimeBitLinear (128 -> 128)",
         "ReLU",
         "",
         "per-weight state s in R",
         "per-weight time tier (Sec 3.3)"],
        C_QUANT, C_QUANT_ED, title="Temporal block (1.58-bit)",
        fontsize=9, title_size=10)
    arrow(98, 107, Y, label="mean over T\n[B, 128]")

    # --- Box 4: Classifier ---
    box(107, Y - 7, 22, 14,
        ["nn.Linear", "(128 -> num_classes)"],
        C_FP32, C_FP32_ED, title="Classifier (FP32)",
        fontsize=9)
    arrow(129, 134, Y, label="logits")

    # --- Time-tier sticker: pointing INTO temporal block from above, no overlap ---
    sticker_x, sticker_y, sticker_w, sticker_h = 70, 38, 18, 8
    ax.add_patch(FancyBboxPatch((sticker_x, sticker_y), sticker_w, sticker_h,
                                 boxstyle="round,pad=0.3,rounding_size=0.5",
                                 facecolor=C_TIME, edgecolor=C_TIME_ED, lw=1.0))
    ax.text(sticker_x + sticker_w/2, sticker_y + sticker_h - 2,
            "time tiers in {inst, short, long}",
            ha="center", va="top", fontsize=8.5, color=C_TIME_ED, weight="bold")
    ax.text(sticker_x + sticker_w/2, sticker_y + sticker_h - 4.5,
            "argmax STE on logits",
            ha="center", va="top", fontsize=7.5, color=C_TIME_ED, style="italic")
    ax.text(sticker_x + sticker_w/2, sticker_y + sticker_h - 6.3,
            "(Sec 3.3)",
            ha="center", va="top", fontsize=7.5, color=C_TIME_ED)
    a = FancyArrowPatch((sticker_x + sticker_w/2, sticker_y),
                        (sticker_x + sticker_w/2, Y + 11),
                        arrowstyle="-|>", mutation_scale=14,
                        color=C_TIME_ED, lw=1.2)
    ax.add_patch(a)

    # --- Per-stage storage labels (well below boxes) ---
    ax.text(8,  6, "input", ha="center", fontsize=8.5, color="#666", style="italic")
    ax.text(36, 6, "~210 KB (1.58-bit)",      ha="center", fontsize=9, color=C_QUANT_ED)
    ax.text(79, 6, "~30 KB (1.58-bit + time_logits)", ha="center", fontsize=9, color=C_QUANT_ED)
    ax.text(118, 6, "~3 KB (FP32)",            ha="center", fontsize=9, color=C_FP32_ED)

    # --- Total storage banner ---
    ax.text(67, 1.5,
            "Total storage: ~240 KB end-to-end "
            "(vs. 4.6 MB FP32 baseline, ~20x compression)",
            ha="center", fontsize=10.5, color="#222",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFF7C4",
                      edgecolor="#B8860B", linewidth=1.0))

    # --- Title ---
    ax.text(67, 48, "TimeBit Architecture for Video Recognition",
            ha="center", fontsize=13, weight="bold")

    # --- Legend (top-left, off the flow) ---
    lx, ly = 2, 41
    sw, sh = 4.5, 2.3
    ax.add_patch(FancyBboxPatch((lx, ly), sw, sh,
                                 boxstyle="round,pad=0.2,rounding_size=0.3",
                                 facecolor=C_QUANT, edgecolor=C_QUANT_ED, lw=1.0))
    ax.text(lx + sw + 1, ly + sh/2, "1.58-bit (BitConv2d / BitLinear)",
            va="center", fontsize=8.5, color=C_QUANT_ED)
    ax.add_patch(FancyBboxPatch((lx, ly - 3.5), sw, sh,
                                 boxstyle="round,pad=0.2,rounding_size=0.3",
                                 facecolor=C_FP32, edgecolor=C_FP32_ED, lw=1.0))
    ax.text(lx + sw + 1, ly - 3.5 + sh/2, "FP32",
            va="center", fontsize=8.5, color=C_FP32_ED)

    save(fig, "fig1_architecture")
    plt.close(fig)


# ============================================================
# Fig 2 — State machine + per-tier dynamics (matplotlib draft for TikZ port)
# ============================================================
def fig2_state_machine():
    print("Fig 2: State machine + tier dynamics...")
    from matplotlib.patches import Rectangle, FancyArrowPatch

    fig, axes = plt.subplots(2, 1, figsize=(9.6, 6.0),
                             gridspec_kw={"height_ratios": [1.5, 1]})

    # ----- Panel (a): single-weight state trajectory (long tier) -----
    ax = axes[0]
    duration   = 30
    refractory = 10
    T_total = 70

    # build state trajectory: s starts at 0; trigger at t=3 -> s=30; decay each step;
    # at s=1, transition to -10 (refractory); recover +1 each step until s=0; idle until t=...
    state = []
    s = 0
    trigger_t = 3
    for t in range(T_total):
        if t < trigger_t:
            state.append(0)
        elif t == trigger_t:
            s = duration
            state.append(s)
        else:
            if s > 1:
                s -= 1
                state.append(s)
            elif s == 1:
                s = -refractory
                state.append(s)
            elif s < 0:
                s += 1
                state.append(s)
            else:  # s == 0, idle
                state.append(s)

    t_arr = np.arange(T_total)
    state_arr = np.array(state)

    # Phase shading
    for t in range(T_total):
        if state_arr[t] > 0:
            ax.axvspan(t - 0.5, t + 0.5, alpha=0.12, color="#0072B2", lw=0)
        elif state_arr[t] < 0:
            ax.axvspan(t - 0.5, t + 0.5, alpha=0.12, color="#D55E00", lw=0)

    ax.plot(t_arr, state_arr, color="#222", linewidth=1.8, marker="o",
            markersize=4)
    ax.axhline(0, color="#888", linewidth=0.7, linestyle="--")
    ax.set_xlim(-1, T_total)
    ax.set_ylim(-15, 35)
    ax.set_xlabel("Time step t (frames)")
    ax.set_ylabel("State $s$")
    ax.set_title("(a) State trajectory of one long-tier weight  "
                 "($\\mathrm{duration}=30$, $\\mathrm{refractory}=10$)",
                 fontsize=10.5, loc="left")

    # Annotations — short labels above the curve, longer descriptions in legend
    ax.annotate("trigger", xy=(trigger_t, 30), xytext=(trigger_t + 5, 33),
                fontsize=10, color="#0072B2",
                arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.0))
    ax.text(trigger_t + 14, 24, "active phase",
            ha="center", fontsize=10, color="#0072B2", weight="bold")
    ax.text(trigger_t + 14, 21, "(s decays $-1$/step)",
            ha="center", fontsize=8.5, color="#0072B2")

    ax.text(trigger_t + 35, -7, "refractory",
            ha="center", fontsize=10, color="#D55E00", weight="bold")
    ax.text(trigger_t + 35, -10, "(silent; $s$ recovers $+1$/step)",
            ha="center", fontsize=8.5, color="#D55E00")

    ax.text(trigger_t + 55, 3.5, "idle (can trigger again)",
            ha="center", fontsize=9, color="#444", style="italic")

    # ----- Panel (b): three tiers responding to a constant-trigger input -----
    # Assume input crosses threshold every frame (typical for active video),
    # so each tier expresses its NATURAL cycle: trigger -> active(d) -> refr(r) -> trigger -> ...
    ax = axes[1]
    T = 64
    first_trigger = 3
    tiers = [
        ("instant",  1,  0, "#56B4E9"),
        ("short",    6,  3, "#0072B2"),
        ("long",    30, 10, "#003366"),
    ]

    for row, (name, dur, refr, color) in enumerate(tiers):
        y = len(tiers) - 1 - row
        cycle = dur + refr
        for t in range(T):
            if t < first_trigger:
                phase = "idle"
            else:
                # Phase within the current cycle (0..cycle-1)
                p = (t - first_trigger) % cycle
                if p < dur:
                    phase = "active"
                else:
                    phase = "refractory"

            if phase == "active":
                ax.add_patch(Rectangle((t - 0.5, y - 0.4), 1, 0.8,
                                        facecolor=color, edgecolor=color,
                                        alpha=0.9))
            elif phase == "refractory":
                ax.add_patch(Rectangle((t - 0.5, y - 0.4), 1, 0.8,
                                        facecolor="white", edgecolor="#D55E00",
                                        hatch="///", linewidth=0.4))
            else:  # idle
                ax.add_patch(Rectangle((t - 0.5, y - 0.4), 1, 0.8,
                                        facecolor="#FAFAFA", edgecolor="#DDD",
                                        linewidth=0.3))

            # For instant tier (cycle=1), draw thin separators every frame so
            # each "active" event is visually distinct rather than one solid block
            if name == "instant" and phase == "active":
                ax.plot([t + 0.5, t + 0.5], [y - 0.4, y + 0.4],
                        color="white", linewidth=0.8)

        ax.text(-1.5, y + 0.1, f"{name}", ha="right", va="center",
                fontsize=10.5, color=color, weight="bold")
        ax.text(-1.5, y - 0.25, f"d={dur}, r={refr}", ha="right", va="center",
                fontsize=8, color="#666")

    # Trigger arrow
    ax.annotate("input trigger\n(per frame)",
                xy=(first_trigger, 2.45), xytext=(first_trigger + 5, 3.2),
                fontsize=9, color="#222",
                arrowprops=dict(arrowstyle="->", color="#222", lw=1.0))

    ax.set_xlim(-13, T + 1)
    ax.set_ylim(-0.7, 3.7)
    ax.set_xlabel("Time step t (frames)")
    ax.set_yticks([])
    ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
    ax.set_title("(b) Three time tiers under per-frame trigger input "
                 "(blue=active, hatched=refractory, gray=idle)",
                 fontsize=10.5, loc="left")
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.grid(False)

    fig.suptitle("TimeBit state machine and per-tier dynamics",
                 y=1.00, fontsize=12, weight="bold")
    fig.tight_layout()
    save(fig, "fig2_state_machine")
    plt.close(fig)


# ============================================================
# Fig 3 — Accuracy bar chart
# ============================================================
def fig3_accuracy_bars():
    print("Fig 3: Accuracy bar chart...")
    models  = ["TimeBit", "Pure BitNet", "CNN+LSTM", "ConvLSTM"]
    colors  = [C_TIMEBIT, C_BITNET, C_CNNLSTM, C_CONVLSTM]
    storage = ["240 KB", "217 KB", "4.6 MB", "1 MB"]

    ucf101_mean = [30.20, 28.18, 28.94, 16.38]
    ucf101_std  = [ 1.71,  0.65,  0.18,  1.45]
    hmdb51_mean = [12.21, 11.68, 11.72,  8.85]
    hmdb51_std  = [ 0.53,  0.81,  0.36,  0.33]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=False)

    err_kw = dict(capsize=6, capthick=1.4, elinewidth=1.2, ecolor="#222")

    for ax, (mean, std, dataset) in zip(
        axes, [(ucf101_mean, ucf101_std, "UCF101"),
               (hmdb51_mean, hmdb51_std, "HMDB51")]
    ):
        x = np.arange(len(models))
        bars = ax.bar(x, mean, yerr=std, color=colors,
                      edgecolor="black", linewidth=0.7, alpha=0.95,
                      error_kw=err_kw)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{m}\n{s}" for m, s in zip(models, storage)])
        ax.set_ylabel(f"Best test acc on {dataset} (%)")
        # value labels on top
        for bar, m, s in zip(bars, mean, std):
            ax.text(bar.get_x() + bar.get_width()/2, m + s + 0.4,
                    f"{m:.1f}", ha="center", va="bottom")
        # chance level
        chance = 1/101*100 if dataset == "UCF101" else 1/51*100
        ax.axhline(chance, color="black", linestyle=":", linewidth=1.2, alpha=0.85)
        ax.text(len(models) - 0.5, chance + 0.3, f"chance ({chance:.1f}%)",
                fontsize=10, color="black", weight="bold", ha="right")
        ax.set_ylim(0, max(mean) + max(std) + 4)

    fig.tight_layout()
    save(fig, "fig3_accuracy_bars")
    plt.close(fig)


# ============================================================
# Fig 4 — Mechanism stability: std(acc) vs std(saving)
# ============================================================
def fig4_mechanism_stability():
    print("Fig 4: Mechanism stability...")
    datasets = ["UCF101", "HMDB51"]
    std_acc    = [1.71, 0.53]   # pp
    std_saving = [0.75, 0.43]   # pp

    x = np.arange(len(datasets))
    width = 0.35

    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    bars1 = ax.bar(x - width/2, std_acc,    width, color=C_ACC,
                   edgecolor="black", linewidth=0.7,
                   label=r"$\sigma$(test accuracy)")
    bars2 = ax.bar(x + width/2, std_saving, width, color=C_SAVING,
                   edgecolor="black", linewidth=0.7,
                   label=r"$\sigma$(motion-vs-static saving)")

    for bar, v in zip(bars1, std_acc):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.04,
                f"{v:.2f}", ha="center", va="bottom")
    for bar, v in zip(bars2, std_saving):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.04,
                f"{v:.2f}", ha="center", va="bottom")

    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.set_ylabel("Seed-to-seed std (pp)")
    ax.legend(loc="upper right", frameon=False)
    ax.set_ylim(0, max(std_acc) * 1.25)
    fig.tight_layout()
    save(fig, "fig4_mechanism_stability")
    plt.close(fig)


# ============================================================
# Fig 5 — Storage compression Pareto
# ============================================================
def fig5_storage_pareto():
    print("Fig 5: Storage Pareto...")
    # storage in KB (log scale handles range), acc as mean +/- std
    data_ucf101 = [
        ("TimeBit",     240, 30.20, 1.71, C_TIMEBIT,  "o"),
        ("Pure BitNet", 217, 28.18, 0.65, C_BITNET,   "s"),
        ("CNN+LSTM",   4600, 28.94, 0.18, C_CNNLSTM,  "^"),
        ("ConvLSTM",   1000, 16.38, 1.45, C_CONVLSTM, "D"),
    ]
    data_hmdb51 = [
        ("TimeBit",     240, 12.21, 0.53, C_TIMEBIT,  "o"),
        ("Pure BitNet", 217, 11.68, 0.81, C_BITNET,   "s"),
        ("CNN+LSTM",   4600, 11.72, 0.36, C_CNNLSTM,  "^"),
        ("ConvLSTM",   1000,  8.85, 0.33, C_CONVLSTM, "D"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=False)
    for ax, data, dataset in zip(axes, [data_ucf101, data_hmdb51],
                                  ["UCF101", "HMDB51"]):
        for name, kb, acc, std, color, marker in data:
            ax.errorbar(kb, acc, yerr=std, color="#222", marker=marker,
                        markerfacecolor=color, markersize=11,
                        capsize=6, capthick=1.4, elinewidth=1.2,
                        linewidth=0, markeredgecolor="black",
                        markeredgewidth=0.7)
        ax.set_xscale("log")
        ax.set_xlabel("Storage (KB, log scale)")
        ax.set_ylabel(f"Best test acc on {dataset} (%)")
        ax.set_xlim(100, 10000)
        # Major ticks labeled at 10^n; minor ticks (2..9)x10^n unlabeled
        # give the log-spacing visual cue without label clutter.
        from matplotlib.ticker import LogLocator, LogFormatterMathtext, NullFormatter
        ax.xaxis.set_major_locator(LogLocator(base=10))
        ax.xaxis.set_major_formatter(LogFormatterMathtext(base=10))
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1))
        ax.xaxis.set_minor_formatter(NullFormatter())
        # seaborn-paper hides minor ticks by default; turn them back on so the
        # log spacing is visually obvious between 10^n labeled majors.
        ax.tick_params(axis="x", which="minor", length=5, width=1.0,
                       color="#000", direction="out", bottom=True, top=False)
        ax.tick_params(axis="x", which="major", length=8, width=1.2,
                       color="#000", direction="out", bottom=True, top=False)
        # Compression arrow placed in the empty band between top points and ConvLSTM
        if dataset == "UCF101":
            arrow_y = 22.0
            text_y  = 22.6
        else:
            arrow_y = 10.4
            text_y  = 10.5
        ax.annotate("", xy=(260, arrow_y), xytext=(4400, arrow_y),
                    arrowprops=dict(arrowstyle="<->", color="#666", lw=1.2))
        ax.text(np.sqrt(240*4600), text_y,
                r"$\sim$20$\times$ smaller storage",
                ha="center", color="#444")

    # Shared horizontal legend below the figure. Use Line2D proxies so the
    # legend shows only the marker (the errorbar handle would carry the
    # vertical error-bar line into the legend, which is misleading).
    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([0], [0], marker=marker, linestyle="",
               markerfacecolor=color, markeredgecolor="black",
               markeredgewidth=0.7, markersize=11, label=name)
        for name, _, _, _, color, marker in data_ucf101
    ]
    fig.legend(handles=legend_handles, loc="lower center",
               bbox_to_anchor=(0.5, -0.04), ncol=4, frameon=False,
               handletextpad=0.4, columnspacing=1.5, fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "fig5_storage_pareto")
    plt.close(fig)


# ============================================================
# Fig 6 — Per-tier active fraction breakdown (UCF101, V2, n=3)
# ============================================================
def fig6_per_tier_active_fraction():
    print("Fig 6: Per-tier active fraction breakdown...")
    # Source: paper_experiments_draft.md §6.4 (UCF101, V2+Conv, 3 seeds aggregated).
    # Three input types (motion / static / blank) x three time tiers
    # (instant / short / long).
    tiers = ["instant", "short", "long"]
    motion_mean = [0.597, 0.455, 0.500]
    motion_std  = [0.018, 0.013, 0.013]
    static_mean = [0.473, 0.339, 0.347]
    static_std  = [0.014, 0.006, 0.005]
    blank_mean  = [0.639, 0.449, 0.457]
    blank_std   = [0.038, 0.038, 0.044]

    # Convert to percent for readability
    def pct(xs): return [v * 100 for v in xs]
    motion_mean, motion_std = pct(motion_mean), pct(motion_std)
    static_mean, static_std = pct(static_mean), pct(static_std)
    blank_mean,  blank_std  = pct(blank_mean),  pct(blank_std)

    x = np.arange(len(tiers))
    width = 0.26

    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    err_kw = dict(capsize=5, capthick=1.2, elinewidth=1.0, ecolor="#222")

    bars_m = ax.bar(x - width, motion_mean, width, yerr=motion_std,
                    color=_PASTEL[1], edgecolor="black", linewidth=0.7,
                    label="motion", error_kw=err_kw)
    bars_s = ax.bar(x,         static_mean, width, yerr=static_std,
                    color=_PASTEL[0], edgecolor="black", linewidth=0.7,
                    label="static", error_kw=err_kw)
    bars_b = ax.bar(x + width, blank_mean,  width, yerr=blank_std,
                    color=_PASTEL[7], edgecolor="black", linewidth=0.7,
                    label="blank",  error_kw=err_kw)

    for bars, means, stds in [(bars_m, motion_mean, motion_std),
                              (bars_s, static_mean, static_std),
                              (bars_b, blank_mean,  blank_std)]:
        for bar, m, s in zip(bars, means, stds):
            ax.text(bar.get_x() + bar.get_width()/2, m + s + 0.8,
                    f"{m:.1f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(tiers)
    ax.set_xlabel("Time tier")
    ax.set_ylabel("Active fraction (%)")
    ax.set_ylim(0, max(motion_mean + static_mean + blank_mean) + 12)
    ax.legend(loc="upper right", frameon=False, ncol=3,
              handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout()
    save(fig, "fig6_per_tier_active_fraction")
    plt.close(fig)


# ============================================================
# Fig 7 — Cross-dataset saving consistency
# ============================================================
def fig7_cross_dataset_saving():
    print("Fig 7: Cross-dataset saving consistency...")
    # KTH and UCF11 are single-seed; UCF101 and HMDB51 are 3-seed mean +/- std
    datasets = ["KTH",  "UCF11", "UCF101",         "HMDB51"]
    means    = [30.0,    67.0,    25.97,            20.47]
    stds     = [None,    None,     0.75,             0.43]
    train_sz = [480,     1266,    10699,            4562]
    classes  = [6,       11,      101,              51]

    colors = [C_KTH, C_UCF11, C_TIMEBIT, C_TIMEBIT]
    edge   = ["black"] * 4

    x = np.arange(len(datasets))
    fig, ax = plt.subplots(figsize=(5.0, 3.5))

    yerr = [s if s is not None else 0 for s in stds]
    err_kw = dict(capsize=6, capthick=1.4, elinewidth=1.2, ecolor="#222")
    bars = ax.bar(x, means, yerr=yerr, color=colors,
                  edgecolor=edge, linewidth=0.7, alpha=0.95,
                  error_kw=err_kw)

    # Distinguish single-seed vs multi-seed via hatching on single-seed bars
    bars[0].set_hatch("//")
    bars[1].set_hatch("//")

    for bar, m, s in zip(bars, means, stds):
        if s is None:
            label = f"{m:.0f}%\n(n=1)"
        else:
            label = f"{m:.1f}$\\pm${s:.2f}\n(n=3)"
        ax.text(bar.get_x() + bar.get_width()/2,
                m + (s or 0) + 1.5,
                label, ha="center", va="bottom")

    ax.axhline(20, color="black", linestyle=":", linewidth=0.8, alpha=0.5)
    ax.text(len(datasets) - 0.05, 21.5, "20% floor",
            color="black", alpha=0.6, ha="right")

    # Multi-line xticklabels: dataset + (train, classes) compactly
    xticklabels = [f"{d}\n({n:,} train,\n{c} cls)"
                   for d, n, c in zip(datasets, train_sz, classes)]
    ax.set_xticks(x)
    ax.set_xticklabels(xticklabels)
    ax.set_ylabel("Active fraction reduction\n(motion vs static, %)")
    ax.set_ylim(0, 82)
    ax.set_yticks([0, 20, 40, 60, 80])

    fig.tight_layout()
    save(fig, "fig7_cross_dataset_saving")
    plt.close(fig)


# ============================================================
if __name__ == "__main__":
    print(f"Output dir: {OUT}\n")
    fig1_architecture()
    fig2_state_machine()
    fig3_accuracy_bars()
    fig4_mechanism_stability()
    fig5_storage_pareto()
    fig6_per_tier_active_fraction()
    fig7_cross_dataset_saving()
    print(f"\nDone. Files in {OUT}:")
    for f in sorted(OUT.glob("*")):
        print(f"  {f.name}")
