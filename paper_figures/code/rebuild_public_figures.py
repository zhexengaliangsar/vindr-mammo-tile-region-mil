"""Rebuild the manuscript figures from aggregate, identifier-free figure_data/*.csv.

Run from any directory with: python code/rebuild_public_figures.py
The private prediction archive is needed only by build_figure_data.py.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "figure_data"
FIG = ROOT / "figures"






def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIG / f"{name}.png", dpi=320, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def tidy(ax):
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#4d555a")
        ax.spines[spine].set_linewidth(0.7)


def figure2():
    d = pd.read_csv(DATA / "figure2_paired_comparisons.csv")
    label_map = {
        "T_ABMIL - G_ABMIL": "T_ABMIL − G_ABMIL\ntiles vs regions (primary)",
        "T_ABMIL - G_CLS": "T_ABMIL − G_CLS\ntiles vs global token",
        "G_ABMIL - G_CLS": "G_ABMIL − G_CLS\nregions vs global token",
        "T_ABMIL - T_MEAN": "T_ABMIL − T_MEAN\ntile model: attention vs mean pooling",
        "T_ABMIL - T_ABMIL_CE": "T_ABMIL − T_ABMIL_CE\ntile model: ordinal vs nominal output",
        "T_ABMIL - T_ABMIL_CC": "T_ABMIL − T_ABMIL_CC\ntile model: two views vs CC only",
        "T_ABMIL - T_ABMIL_MLO": "T_ABMIL − T_ABMIL_MLO\ntile model: two views vs MLO only",
    }
    order = list(label_map)
    d = d.set_index("comparison").loc[order].reset_index()
    y = np.arange(len(d))[::-1].astype(float)
    y[0] += 0.35  # separate the primary contrast from the exploratory ones
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    for idx, r in d.iterrows():
        primary = idx == 0
        color = "#000000" if primary else "#6b747b"
        ax.errorbar(float(r.estimate), y[idx],
                    xerr=[[float(r.estimate) - float(r.ci_lo)], [float(r.ci_hi) - float(r.estimate)]],
                    fmt="o" if primary else "s", color=color, ecolor=color,
                    markerfacecolor=color if primary else "white",
                    markeredgewidth=1.2, markersize=6.2 if primary else 5.0, capsize=3.0 if primary else 2.4,
                    linewidth=2.0 if primary else 1.1, zorder=3)
        ax.text(1.015, y[idx], f"{r.estimate:.3f} ({r.ci_lo:.3f} to {r.ci_hi:.3f})".replace("-", "−"),
                transform=ax.get_yaxis_transform(), ha="left", va="center", clip_on=False, fontsize=7.6, color="#000000" if primary else "#3b4248",
                fontweight="bold" if primary else "normal")
    ax.axvline(0, color="#000000", linewidth=1.0, zorder=2)
    ax.axhline((y[0] + y[1]) / 2, color="#9aa2a8", linewidth=0.7)
    ax.text(0.108, (y[0] + y[1]) / 2 - 0.16, "Exploratory comparisons", ha="right", fontsize=7.6, color="#4d555a",
            style="italic", va="top")
    ax.set_yticks(y, [label_map[k] for k in order])
    ax.set_xlabel("Paired difference in AUROC, BI-RADS 4–5 vs 1–3 (first model minus second; 95% CI)")
    ax.set_xlim(-0.032, 0.11)
    ax.set_ylim(-0.6, y[0] + 0.6)
    ax.set_xticks([-0.02, 0, 0.02, 0.04, 0.06, 0.08])
    ax.set_xticklabels(["−0.02", "0", "0.02", "0.04", "0.06", "0.08"])
    ax.grid(axis="x", color="#cfd4d7", linewidth=0.5)
    ax.tick_params(axis="y", length=0, pad=6, labelsize=8.1)
    tidy(ax)
    fig.subplots_adjust(left=0.33, right=0.785, top=0.98, bottom=0.13)
    ax.text(1.015, y[0] + 0.48, "Estimate (95% CI)", transform=ax.get_yaxis_transform(), ha="left", fontsize=7.6, color="#4d555a", fontweight="bold")
    save(fig, "figure2")


def confusion(ax, d, model, labels, norm):
    q = d[d.model_id == model].pivot(index="reference_birads", columns="predicted_birads",
                                     values="within_reference_proportion").loc[labels, labels]
    c = d[d.model_id == model].pivot(index="reference_birads", columns="predicted_birads",
                                     values="count").loc[labels, labels]
    image = ax.imshow(q.to_numpy(), cmap="Greys", norm=norm, interpolation="nearest")
    for r in range(5):
        for col in range(5):
            prop = float(q.iloc[r, col])
            color = "white" if prop >= 0.55 else "#101010"
            ax.text(col, r - 0.13, f"{int(c.iloc[r, col])}", ha="center", va="center", color=color,
                    fontsize=10.0, fontweight="bold")
            ax.text(col, r + 0.24, f"{100 * prop:.0f}%", ha="center", va="center", color=color,
                    fontsize=7.4, style="italic")
    ax.set(title=model, xlabel="Predicted BI-RADS (argmax)", ylabel="Reference BI-RADS",
           xticks=range(5), yticks=range(5), xticklabels=labels, yticklabels=labels)
    ax.tick_params(labelsize=9.0, length=0)
    ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def figure4():
    d = pd.read_csv(DATA / "confusion_seed17.csv")
    labels = np.arange(1, 6)
    norm = Normalize(vmin=0, vmax=1)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.75), constrained_layout=True)
    image = None
    for ax, model in zip(axes, ["G_ABMIL", "T_ABMIL"]):
        image = confusion(ax, d, model, labels, norm)
    cbar = fig.colorbar(image, ax=axes, fraction=0.035, pad=0.04)
    cbar.set_label("Proportion of the reference row", fontsize=8.6)
    cbar.ax.tick_params(labelsize=8.2)
    save(fig, "figure4")

    fig, ax = plt.subplots(figsize=(4.6, 4.1), constrained_layout=True)
    image = confusion(ax, d, "G_CLS", labels, norm)
    cbar = fig.colorbar(image, ax=ax, fraction=0.05, pad=0.04)
    cbar.set_label("Proportion of the reference row", fontsize=8.6)
    cbar.ax.tick_params(labelsize=8.2)
    save(fig, "figureS1")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    style()
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_figure1 import main as build_figure1
    from figure3 import figure3, figureS2

    build_figure1()
    figure2()
    figure4()
    figure3()
    figureS2()
    print("Generated Figures 1–4 and Supplementary Figures S1–S2 from identifier-free aggregate data.")


if __name__ == "__main__":
    main()
