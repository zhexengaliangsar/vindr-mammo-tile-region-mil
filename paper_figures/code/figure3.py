"""Figure 3 (discrimination and calibration, seed 17) and Supplementary Figure S2 (calibration, three seeds).
Uses identifier-free aggregate data: exact ROC/PR vertices, decile bins with study-bootstrap intervals."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, FIG = ROOT / "figure_data", ROOT / "figures"
MODELS = ["G_CLS", "G_ABMIL", "T_ABMIL"]
# Colour-blind-checked categorical palette (validated: CVD separation >= 8 dE, normal-vision >= 15 dE).
COLORS = {"G_CLS": "#2a78d6", "G_ABMIL": "#eb6834", "T_ABMIL": "#1baf7a"}
MARKERS = {"G_CLS": "o", "G_ABMIL": "s", "T_ABMIL": "^"}
GRID = dict(color="#e3e6e8", linewidth=0.5)


def _style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10.5,
                         "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9, "pdf.fonttype": 42,
                         "ps.fonttype": 42, "axes.unicode_minus": True, "axes.spines.top": False, "axes.spines.right": False})


def _tidy(ax):
    ax.grid(**GRID)
    ax.set_axisbelow(True)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#4d555a"); ax.spines[s].set_linewidth(0.7)


def _cal(ax, bins, lim, legend):
    for m in MODELS:
        b = bins[bins.model_id == m].sort_values("mean_predicted_probability")
        x, yv = b.mean_predicted_probability.to_numpy(), b.observed_positive_fraction.to_numpy()
        err = np.vstack([yv - b.observed_ci_lo.to_numpy(), b.observed_ci_hi.to_numpy() - yv])
        ax.plot(x, yv, color=COLORS[m], linewidth=0.9, zorder=2)
        ax.errorbar(x, yv, yerr=err, fmt=MARKERS[m], color=COLORS[m], markersize=5, markerfacecolor="white",
                    markeredgewidth=1.1, elinewidth=0.8, capsize=2, zorder=3, label=m)
    ax.plot([0, lim], [0, lim], color="#6b6b6b", linewidth=0.8, linestyle=":")
    ax.set(xlim=(0, lim), ylim=(0, lim))
    if legend:
        ax.legend(loc="upper left", frameon=False, handlelength=1.2)
    _tidy(ax)


def figure3():
    _style()
    roc = pd.read_csv(DATA / "figure3_roc_seed17.csv")
    pr = pd.read_csv(DATA / "figure3_pr_seed17.csv")
    met = pd.read_csv(DATA / "figure3_metrics_seed17.csv").set_index("model_id")
    bins = pd.read_csv(DATA / "figure3_calibration_bins_seed17.csv")
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 7.9))
    (a, b), (c, d) = axs
    for m in MODELS:
        r, p, k = roc[roc.model_id == m], pr[pr.model_id == m], met.loc[m]
        a.plot(r.fpr, r.sensitivity, color=COLORS[m], linewidth=1.1,
               label=f"{m}  {k.AUROC_seed17:.3f} ({k.auroc_lo:.3f}–{k.auroc_hi:.3f})")
        b.step(p.recall, p.precision, where="post", color=COLORS[m], linewidth=1.1,
               label=f"{m}  {k.AP_seed17:.3f} ({k.ap_lo:.3f}–{k.ap_hi:.3f})")
    a.plot([0, 1], [0, 1], color="#6b6b6b", linewidth=0.8, linestyle=":")
    prev = float(met.iloc[0].prevalence)
    b.axhline(prev, color="#6b6b6b", linewidth=0.8, linestyle=":")
    b.text(0.01, prev + 0.015, f"prevalence {100 * prev:.2f}%", ha="left", va="bottom", fontsize=8.5, color="#555555")
    a.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="False-positive rate", ylabel="Sensitivity", title="(a) ROC")
    b.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="Recall", ylabel="Precision", title="(b) Precision–recall")
    for ax, t in ((a, "AUROC (95% CI)"), (b, "Average precision (95% CI)")):
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False, title=t, title_fontsize=9,
                  fontsize=8.8, handlelength=1.6, alignment="left")
    _cal(c, bins, 0.5, True)
    c.set(xlabel="Mean predicted P(BI-RADS 4–5)", ylabel="Observed proportion BI-RADS 4–5", title="(c) Calibration, decile bins")
    c.add_patch(plt.Rectangle((0, 0), 0.12, 0.12, fill=False, edgecolor="#8a9297", linewidth=0.8, linestyle="--"))
    _cal(d, bins, 0.12, False)
    d.set(xlabel="Mean predicted P(BI-RADS 4–5)", ylabel="Observed proportion BI-RADS 4–5", title="(d) Enlarged view of (c)")
    for ax in (a, b):
        _tidy(ax)
    fig.tight_layout(h_pad=1.6, w_pad=1.2)
    fig.savefig(FIG / "figure3.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(FIG / "figure3.png", dpi=320, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def figureS2():
    _style()
    bins = pd.read_csv(DATA / "figureS2_calibration_bins_three_seeds.csv")
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.7), sharey=True)
    for ax, s in zip(axs, [17, 42, 2026]):
        _cal(ax, bins[bins.seed == s], 0.5, s == 17)
        ax.set(title=f"Seed {s}", xlabel="Mean predicted P(BI-RADS 4–5)")
    axs[0].set_ylabel("Observed proportion BI-RADS 4–5")
    fig.tight_layout(w_pad=1.0)
    fig.savefig(FIG / "figureS2.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(FIG / "figureS2.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


if __name__ == "__main__":
    figure3(); figureS2()
