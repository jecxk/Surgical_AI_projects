"""Generate the detailed illustration / diagram figures for the thesis.

These are schematic figures (no data dependency beyond the learned transition
matrix) that make the method easy to follow step by step:

  fig_data_pipeline   End-to-end data-processing pipeline: raw video -> frames ->
                      labels -> sequences -> tensors (with shapes at each step).
  fig_method_overview Two-part method overview: (A) training the three models,
                      (B) inference-time decoding + calibration.
  fig_decoder_steps   Step-by-step illustration of one streaming Viterbi update.
  fig_three_stage     The three-stage fine-tuning schedule as a timeline.

Outputs -> results/figures/thesis/*.png (300 dpi) + *.pdf (vector, for LaTeX).
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 300,
    "font.size": 11, "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
})

ROOT = Path(__file__).parent.parent
FIG = ROOT / "results" / "figures" / "thesis"
FIG.mkdir(parents=True, exist_ok=True)

PHASE_SHORT = ["Prep", "Calot", "Clip", "Dissect", "Pack", "Clean", "Retract"]
PHASE_COLORS = ["#0ea5e9", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6", "#06b6d4", "#ec4899"]
TEAL, VIOLET, SLATE, AMBER = "#0d9488", "#6d28d9", "#64748b", "#f59e0b"

BLUE, GREEN, YELLOW, RED, GREY = "#e0f2fe", "#dcfce7", "#fef3c7", "#fee2e2", "#f1f5f9"
EDGE = "#94a3b8"


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved thesis/{name}")


def box(ax, x, y, w, h, text, fc, tc="#1c1917", fs=9.5, ec=EDGE, lw=1.1, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.03",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=tc, fontweight="bold" if bold else "normal")


def arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.5, style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=15, lw=lw, color=color))


# ==================================================== data pipeline ==========
def fig_data_pipeline():
    """Raw video -> sampled frames -> aligned labels -> windowed tensors."""
    fig, ax = plt.subplots(figsize=(12.5, 4.4))
    ax.set_xlim(0, 12.5); ax.set_ylim(0, 4.4); ax.axis("off")

    y, h = 2.5, 1.35
    box(ax, 0.15, y, 2.0, h,
        "Raw video\n25 fps, ~30–90 min\n1920×1080", BLUE, bold=True, fs=9)
    box(ax, 2.5, y, 2.15, h,
        "Frame sampling\n1 fps (every 25th)\nOpenCV decode", GREEN, fs=9)
    box(ax, 5.0, y, 2.15, h,
        "Resize + normalise\n224×224\nImageNet mean/std", GREEN, fs=9)
    box(ax, 7.5, y, 2.15, h,
        "Windowing\n8 consecutive\nframes (8 s)", YELLOW, fs=9)
    box(ax, 10.0, y, 2.3, h,
        "Model tensor\n(B, 8, 3, 224, 224)\n+ phase + tools", RED, bold=True, fs=8.8)
    for x in (2.15, 4.65, 7.15, 9.65):
        arrow(ax, x, y + h / 2, x + 0.35, y + h / 2)

    # label track underneath
    ly, lh = 0.55, 1.15
    box(ax, 2.5, ly, 2.15, lh,
        "Phase labels\n25 fps → 1 fps\n(sub-sampled)", "#ede9fe", fs=8.8)
    box(ax, 5.0, ly, 2.15, lh,
        "Tool labels\n7 binary flags\nper frame", "#ede9fe", fs=8.8)
    arrow(ax, 3.55, ly + lh, 3.55, y, color=SLATE, lw=1.2, style="-|>")
    arrow(ax, 6.05, ly + lh, 6.05, y, color=SLATE, lw=1.2, style="-|>")
    arrow(ax, 4.65, ly + lh / 2, 5.0, ly + lh / 2, color=SLATE, lw=1.2)

    ax.text(0.15, 4.15, "Data-processing pipeline (per video)",
            fontsize=12.5, fontweight="bold", color="#1c1917")
    ax.text(6.25, 0.15, "Same augmentation is applied to all 8 frames of a window so the sequence stays consistent.",
            ha="center", fontsize=8.5, color=SLATE, style="italic")
    save(fig, "fig_data_pipeline")


# ==================================================== method overview ========
def fig_method_overview():
    """Two panels: (A) shared training recipe, (B) inference decoding."""
    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    ax.set_xlim(0, 12.5); ax.set_ylim(0, 6.2); ax.axis("off")

    # ---- Panel A: training ----
    ax.add_patch(Rectangle((0.1, 3.3), 12.3, 2.8, fill=False, ec="#cbd5e1", lw=1.0, ls="--"))
    ax.text(0.3, 5.85, "A.  Fair architecture comparison — one identical training pipeline",
            fontsize=11.5, fontweight="bold", color="#1c1917")

    box(ax, 0.35, 3.9, 2.0, 1.5,
        "8-frame\nsequence\n(shared input)", BLUE, fs=9)
    # three backbones
    box(ax, 2.9, 4.75, 3.0, 0.65, "M1  ResNet-50 + BiLSTM", "#dbeafe", fs=9)
    box(ax, 2.9, 3.95, 3.0, 0.65, "M2  EfficientNet-B3 + TCN", "#fef9c3", fs=9)
    box(ax, 2.9, 3.15, 3.0, 0.65, "M3  Swin-Tiny + Transformer", "#fee2e2", fs=9)
    arrow(ax, 2.35, 4.65, 2.9, 5.05)
    arrow(ax, 2.35, 4.65, 2.9, 4.27)
    arrow(ax, 2.35, 4.65, 2.9, 3.47)

    box(ax, 6.4, 3.9, 2.5, 1.5,
        "Shared recipe\nclass weights ·\ntool task · label\nsmoothing · 3 stages", GREEN, fs=8.7)
    for yy in (5.07, 4.27, 3.47):
        arrow(ax, 5.9, yy, 6.4, 4.65, color=SLATE, lw=1.1)
    box(ax, 9.4, 3.9, 2.8, 1.5,
        "Per-frame\nphase logits\n(B, 8, 7)", RED, bold=True, fs=9)
    arrow(ax, 8.9, 4.65, 9.4, 4.65)

    # ---- Panel B: inference ----
    ax.text(0.3, 2.85, "B.  Inference-time decoding and calibration (real-time, causal)",
            fontsize=11.5, fontweight="bold", color="#1c1917")
    yb, hb = 1.1, 1.2
    box(ax, 0.35, yb, 2.2, hb, "Per-frame\nlogits  z_t", RED, fs=9)
    box(ax, 3.0, yb, 2.3, hb, "Temperature\ncalibration\nz_t / T*", "#ede9fe", fs=9)
    box(ax, 5.75, yb, 2.4, hb, "Streaming Viterbi\n+ learned\ntransition table A", YELLOW, fs=8.8)
    box(ax, 8.6, yb, 2.2, hb, "Clean phase\nsequence", TEAL, tc="white", bold=True, fs=9.5)
    for x in (2.55, 5.3, 8.15):
        arrow(ax, x, yb + hb / 2, x + 0.45, yb + hb / 2)
    box(ax, 11.05, yb, 1.25, hb, "0.013\nms/frame", GREY, fs=8.5)
    arrow(ax, 10.8, yb + hb / 2, 11.05, yb + hb / 2, color=SLATE, lw=1.0)

    save(fig, "fig_method_overview")


# ==================================================== decoder steps ==========
def fig_decoder_steps():
    """One streaming Viterbi update, laid out as an even four-box row with a
    balanced bottom band (transition heatmap + explanatory note)."""
    A = np.array(json.loads((ROOT / "results" / "causal_benchmark.json").read_text())
                 ["transition_matrix_learned"])
    fig, ax = plt.subplots(figsize=(11.5, 4.2))
    ax.set_xlim(0, 11.5); ax.set_ylim(0, 4.2); ax.axis("off")
    ax.text(0.3, 3.95, "One streaming decoder update (no lookahead)",
            fontsize=13, fontweight="bold")

    # ---- top row: four evenly spaced boxes ----
    n_box = 4
    margin, gap = 0.3, 0.45
    total = 11.5 - 2 * margin
    bw = (total - (n_box - 1) * gap) / n_box   # equal width
    by, bh = 2.35, 1.15
    xs = [margin + k * (bw + gap) for k in range(n_box)]
    texts = [
        (r"State  $\alpha_{t-1}$" + "\n\nbest score of a path\nending in each phase", BLUE, "#1c1917"),
        (r"1.  Transition" + "\n\n" + r"$\max_{c'}[\alpha_{t-1}[c']$" + "\n" + r"$+\ \log A[c',c]]$", YELLOW, "#1c1917"),
        (r"2.  Emission" + "\n\n" + r"$+\ \log\,\mathrm{softmax}$" + "\n" + r"$(z_t / T^\star)$", "#ede9fe", "#1c1917"),
        (r"New state  $\alpha_t$" + "\n\npredict" + "\n" + r"$\arg\max_c \alpha_t[c]$", TEAL, "white"),
    ]
    for x, (txt, fc, tc) in zip(xs, texts):
        box(ax, x, by, bw, bh, txt, fc, tc=tc, fs=9, bold=(fc == TEAL))
    for k in range(n_box - 1):
        x_end = xs[k] + bw
        arrow(ax, x_end + 0.05, by + bh / 2, x_end + gap - 0.05, by + bh / 2)

    # ---- bottom band: heatmap (left) + note (right), vertically centred ----
    band_cy = 1.05
    # heatmap
    n = 7
    cell = 0.20
    grid_w = n * cell
    x0 = margin + 0.35
    y0 = band_cy - grid_w / 2
    for i in range(n):
        for j in range(n):
            shade = plt.cm.viridis(A[i, j])
            ax.add_patch(Rectangle((x0 + j * cell, y0 + (n - 1 - i) * cell), cell, cell,
                                   fc=shade, ec="white", lw=0.4))
    ax.add_patch(Rectangle((x0, y0), grid_w, grid_w, fill=False, ec=EDGE, lw=1.0))
    ax.text(x0 + grid_w / 2, y0 + grid_w + 0.16,
            "Learned transition table A", ha="center", fontsize=9,
            fontweight="bold", color="#1c1917")
    ax.text(x0 + grid_w / 2, y0 - 0.18, "to phase (t+1)", ha="center", fontsize=7.5, color=SLATE)
    ax.text(x0 - 0.16, band_cy, "from (t)", rotation=90, va="center", ha="center",
            fontsize=7.5, color=SLATE)

    # explanatory note, aligned to the box row on the right
    note_x = xs[1]
    ax.text(note_x, band_cy + 0.35,
            "The update reads only the previous state and the current frame,",
            fontsize=9.2, color="#334155", va="center")
    ax.text(note_x, band_cy + 0.02,
            "so it uses no future information and can run live during surgery.",
            fontsize=9.2, color="#334155", va="center")
    ax.text(note_x, band_cy - 0.31,
            r"Each step is a $7\times7$ max — far below one 25 fps frame interval (40 ms).",
            fontsize=9.2, color="#334155", va="center")

    save(fig, "fig_decoder_steps")


# ==================================================== three-stage schedule ===
def fig_three_stage():
    """Timeline of the three-stage fine-tuning curriculum."""
    fig, ax = plt.subplots(figsize=(12, 3.0))
    ax.set_xlim(0, 12); ax.set_ylim(0, 3.0); ax.axis("off")
    ax.text(0.1, 2.75, "Three-stage fine-tuning schedule", fontsize=12.5, fontweight="bold")

    stages = [
        (0.3, 3.4, "#dbeafe", "Stage 1  (5 ep)", "backbone FROZEN\ntrain temporal + heads", "lr 1e-4"),
        (4.0, 3.4, "#dcfce7", "Stage 2  (10 ep)", "backbone FROZEN\ncontinue training", "lr 1e-4, cosine"),
        (7.7, 4.0, "#fee2e2", "Stage 3  (10 ep)", "backbone UNFROZEN\nend-to-end fine-tune", "lr 1e-4 / 1e-5 split"),
    ]
    for x, w, fc, title, body, lr in stages:
        box(ax, x, 0.7, w, 1.4, title + "\n\n" + body, fc, fs=9, bold=False)
        ax.text(x + w / 2, 0.45, lr, ha="center", fontsize=8, color=SLATE, style="italic")
    arrow(ax, 3.7, 1.4, 4.0, 1.4, color=SLATE)
    arrow(ax, 7.4, 1.4, 7.7, 1.4, color=SLATE)
    ax.text(11.9, 1.4, "early stop:\n5 epochs\nno val-F1 gain",
            ha="right", fontsize=8, color=SLATE)
    save(fig, "fig_three_stage")


def main():
    print("Generating illustration figures …")
    fig_data_pipeline()
    fig_method_overview()
    fig_decoder_steps()
    fig_three_stage()
    print("Done ->", FIG)


if __name__ == "__main__":
    main()
