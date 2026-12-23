"""Draw manuscript figures (vector PDF, one file per figure) from released result files only."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

P3 = Path(__file__).resolve().parents[1]
ROOT = P3.parent
OUT = P3 / "manuscript" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 9.5, "axes.labelsize": 9.5, "xtick.labelsize": 9,
                     "ytick.labelsize": 9, "legend.fontsize": 9, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
W = 6.0
INK, GREY, ACC = "#1f1f1f", "#9a9a9a", "#1b5e8a"


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}_preview.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


# ---------- Figure 1: dose ruler and preregistered workflow (schematic, no data)
def fig_ruler():
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    ax.set_xlim(0, 13.2); ax.set_ylim(0, 8); ax.axis("off")

    def box(x, y, w, h, text, fc="white"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.12", fc=fc, ec=INK, lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.6, linespacing=1.25)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=INK))

    ax.text(0.05, 7.8, "(a) Dose ruler", fontsize=9.5, fontweight="bold", va="top")
    box(0.1, 5.0, 2.9, 2.2, "Healthy data:\ntolerance per tag\n$tol_T$")
    box(3.45, 5.0, 2.9, 2.2, "Event window:\nmax deviation\nfrom pre-onset\nbaseline")
    box(6.8, 5.0, 2.9, 2.2, "$R=\\max_T$ (dev / $tol_T$)\nfor events and\n500 pseudo-labels")
    box(10.15, 5.0, 2.95, 2.2, "$c$ = 95th pct. of $R$\non pseudo-labels;\n$D = R/c$")
    for x in (3.0, 6.35, 9.7):
        arrow(x, 6.1, x + 0.45, 6.1)
    ax.text(0.05, 4.45, "(b) Preregistered single-run workflow", fontsize=9.5, fontweight="bold", va="top")
    steps = ["Write gates,\nforecasts,\noutcome\ntable", "Freeze code;\nrehearse\noff the\ntest data", "Hash plan\nand code\n(SHA-256)",
             "Open test\ndata; one\nrun, no\nre-runs", "Report\nlabels as\nwritten; log\ndeviations"]
    for i, s in enumerate(steps):
        box(0.1 + i * 2.65, 1.1, 2.2, 2.5, s)
        if i < 4:
            arrow(2.3 + i * 2.65, 2.35, 2.75 + i * 2.65, 2.35)
    ax.text(6.6, 0.35, "Exploratory analyses are written down and hashed before they are computed\nand never change a gate label",
            ha="center", fontsize=8.6, style="italic")
    save(fig, "fig1_ruler_workflow")


# ---------- Figure 2: main result, HAI H1 and TEP R3 side by side
def fig_main():
    h = pd.read_csv(ROOT / "l1" / "run_2305" / "h1_attacks_main.csv")
    c = pd.read_csv(ROOT / "l1t" / "run_tep" / "cells_main.csv")
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.8))
    ax[0].scatter(h.log2D, h.p, s=14, color=ACC, edgecolor="none", alpha=0.85)
    ax[0].set_xlabel("$\\log_2 D$ (own ruler)")
    ax[0].set_ylabel("Fraction of 14 detectors\nthat detect the event")
    ax[0].set_title("(a) HAI 23.05, 52 attacks (H1)")
    ax[1].scatter(c.log2D_med, c.det_rate, s=14, color=INK, edgecolor="none", alpha=0.75)
    ax[1].set_xlabel("Median $\\log_2 D$ of cell")
    ax[1].set_ylabel("Cell detection rate\n(mean over 14 detectors)")
    ax[1].set_title("(b) TEP Mode 1, 111 fault cells (R3)")
    for a in ax:
        a.axvline(0, color=GREY, lw=0.7, ls="--"); a.set_ylim(-0.03, 1.03)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "fig2_main_h1_r3")


# ---------- Figure 3: TEP detection rate by preset magnitude
def fig_levels():
    c = pd.read_csv(ROOT / "l1t" / "run_tep" / "cells_main.csv")
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.8))
    for k, g in c.groupby("idv"):
        g = g.sort_values("mag")
        ax[0].plot(g.mag, g.det_rate, color=GREY, lw=0.6, alpha=0.8)
        ax[1].plot(g.mag, g.log2D_med, color=GREY, lw=0.6, alpha=0.8)
    md = c.groupby("mag")[["det_rate", "log2D_med"]].median()
    ax[0].plot(md.index, md.det_rate, color=ACC, lw=2.0, marker="o", ms=4, label="median over faults")
    ax[1].plot(md.index, md.log2D_med, color=ACC, lw=2.0, marker="o", ms=4, label="median over faults")
    ax[0].set_ylabel("Cell detection rate"); ax[1].set_ylabel("Median $\\log_2 D$ of cell")
    ax[0].set_title("(a) Detection rate"); ax[1].set_title("(b) Dose")
    for a in ax:
        a.set_xlabel("Preset fault magnitude (%)"); a.set_xticks([25, 50, 75, 100])
        a.spines[["top", "right"]].set_visible(False)
    ax[1].axhline(0, color=INK, lw=0.6, ls="--")
    ax[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "fig3_tep_levels")


# ---------- Figure 4: where the doses fall (HAI common ruler; TEP per run)
def fig_bands():
    h = pd.read_csv(ROOT / "l1" / "run_2305" / "h2_attacks_main.csv")
    r = pd.read_csv(ROOT / "l1t" / "run_tep" / "runs_main.csv")
    r = r[np.isfinite(r.log2D)]
    bins = np.arange(-2, 14.5, 0.5)
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.6))
    for v, col in (("22.04", GREY), ("23.05", ACC)):
        x = h.loc[h.version.astype(str) == v, "log2D"]
        ax[0].hist(np.clip(x, -2, 14), bins=bins, histtype="step", lw=1.2, color=col, label=f"HAI {v} ({len(x)})")
    ax[0].set_title("(a) HAI attacks, common ruler $D^*$")
    ax[0].set_xlabel("$\\log_2 D^*$"); ax[0].set_ylabel("Attacks")
    ax[0].legend(frameon=False, loc="upper right")
    ax[1].hist(np.clip(r.log2D, -2, 14), bins=bins, histtype="step", lw=1.2, color=INK)
    ax[1].set_title(f"(b) TEP fault runs ({len(r):,})")
    ax[1].set_xlabel("$\\log_2 D$"); ax[1].set_ylabel("Runs")
    for a in ax:
        for x in (0, 2, 5):
            a.axvline(x, color=GREY, lw=0.7, ls="--")
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "fig4_dose_bands")
    band = lambda s: pd.cut(s, [-np.inf, 0, 2, 5, np.inf], right=False, labels=["<0", "[0,2)", "[2,5)", ">=5"]).value_counts().sort_index().to_dict()
    print("TEP run bands:", band(r.log2D), "n", len(r))
    for v in ("22.04", "23.05"):
        print("HAI", v, band(h.loc[h.version.astype(str) == v, "log2D"]))


if __name__ == "__main__":
    fig_ruler(); fig_main(); fig_levels(); fig_bands()
    print("figures ->", OUT.relative_to(P3))
