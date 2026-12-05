from pathlib import Path
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
if "VINDR_RESULTS_DIR" not in os.environ:
    raise SystemExit("Set VINDR_RESULTS_DIR to the run folder written by the notebook (it holds the row-level predictions).")
RESULTS = Path(os.environ["VINDR_RESULTS_DIR"])
OUT = ROOT / "figure_data"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = ["G_CLS", "G_ABMIL", "T_ABMIL"]
SEED = 17
LABELS = np.arange(1, 6)
GRID = np.linspace(0, 1, 201)
BASE = None
PRED = {}

for model in MODELS:
    frame = pd.read_parquet(RESULTS / "predictions" / model / f"test_{SEED}.parquet")
    frame = frame.sort_values(["study_id", "laterality"]).reset_index(drop=True)
    key = frame[["study_id", "breast_id", "laterality", "birads"]]
    if BASE is None:
        BASE = key.copy()
    elif not key.equals(BASE):
        raise ValueError(f"Test rows or labels differ for {model}, seed {SEED}.")
    PRED[model] = frame

y = (BASE["birads"].to_numpy() >= 4).astype(int)
prevalence = float(y.mean())
curve_metrics = []
roc_rows, pr_rows, calibration_rows, confusion_rows = [], [], [], []

for model in MODELS:
    frame = PRED[model]
    score = frame["p_ge4"].to_numpy(dtype=float)
    auc = float(roc_auc_score(y, score))
    ap = float(average_precision_score(y, score))
    curve_metrics.append({
        "model_id": model,
        "seed": SEED,
        "n_test_breasts": int(len(y)),
        "n_positive_reference": int(y.sum()),
        "prevalence": prevalence,
        "AUROC_seed17": auc,
        "AP_seed17": ap,
    })

    fpr, tpr, _ = roc_curve(y, score)
    tpr_grid = np.interp(GRID, fpr, tpr)
    for x, yy in zip(GRID, tpr_grid):
        roc_rows.append({"model_id": model, "fpr": float(x), "sensitivity": float(yy)})

    precision, recall, _ = precision_recall_curve(y, score)
    order = np.argsort(recall)
    precision_grid = np.interp(GRID, recall[order], precision[order])
    for x, yy in zip(GRID, precision_grid):
        pr_rows.append({"model_id": model, "recall": float(x), "precision": float(yy)})

    # Quantile deciles; duplicate cut points are collapsed so tied scores stay together.
    edges = np.unique(np.quantile(score, np.linspace(0, 1, 11)))
    if len(edges) < 2:
        raise ValueError(f"Calibration score has fewer than two distinct values for {model}.")
    bins = np.clip(np.searchsorted(edges, score, side="right") - 1, 0, len(edges) - 2)
    for b in np.unique(bins):
        mask = bins == b
        calibration_rows.append({
            "model_id": model,
            "seed": SEED,
            "bin_index": int(b + 1),
            "n": int(mask.sum()),
            "mean_predicted_probability": float(score[mask].mean()),
            "observed_positive_fraction": float(y[mask].mean()),
        })

    cm = confusion_matrix(frame["birads"].to_numpy(), frame["y_pred"].to_numpy(), labels=LABELS)
    row_sums = cm.sum(axis=1, keepdims=True)
    row_prop = cm / np.maximum(row_sums, 1)
    for i, ref in enumerate(LABELS):
        for j, pred in enumerate(LABELS):
            confusion_rows.append({
                "model_id": model,
                "seed": SEED,
                "reference_birads": int(ref),
                "predicted_birads": int(pred),
                "count": int(cm[i, j]),
                "within_reference_proportion": float(row_prop[i, j]),
            })

paired = pd.read_csv(RESULTS / "metrics" / "paired_comparisons.csv")
paired = paired[(paired["metric"] == "AUROC_4_5")].copy()
expected = {
    "T_ABMIL - G_ABMIL", "T_ABMIL - G_CLS", "G_ABMIL - G_CLS",
    "T_ABMIL - T_MEAN", "T_ABMIL - T_ABMIL_CE",
    "T_ABMIL - T_ABMIL_CC", "T_ABMIL - T_ABMIL_MLO",
}
paired = paired[paired["comparison"].isin(expected)]
if set(paired["comparison"]) != expected:
    raise ValueError("The seven expected AUROC comparisons are not present.")
paired[["kind", "comparison", "estimate", "ci_lo", "ci_hi"]].to_csv(
    OUT / "figure2_paired_comparisons.csv", index=False, float_format="%.10g"
)
pd.DataFrame(roc_rows).to_csv(OUT / "figure3_roc_seed17.csv", index=False, float_format="%.10g")
pd.DataFrame(pr_rows).to_csv(OUT / "figure3_pr_seed17.csv", index=False, float_format="%.10g")
pd.DataFrame(calibration_rows).to_csv(OUT / "figure3_calibration_bins_seed17.csv", index=False, float_format="%.10g")
pd.DataFrame(curve_metrics).to_csv(OUT / "figure3_metrics_seed17.csv", index=False, float_format="%.10g")
pd.DataFrame(confusion_rows).to_csv(OUT / "confusion_seed17.csv", index=False, float_format="%.10g")

# Verify the documented test-set category counts without exporting study or breast identifiers.
expected_rows = np.array([1341, 467, 93, 76, 23])
for model in MODELS:
    got = np.array([
        sum(r["count"] for r in confusion_rows if r["model_id"] == model and r["reference_birads"] == k)
        for k in LABELS
    ])
    if not np.array_equal(got, expected_rows):
        raise ValueError(f"Unexpected confusion-matrix row totals for {model}: {got.tolist()}")

print(f"Wrote aggregate figure data for {len(y)} test breasts ({int(y.sum())} positive-reference); no identifiers or row-level scores were saved.")
print(pd.DataFrame(curve_metrics).to_string(index=False))
print("Calibration bin coordinates and n are in figure3_calibration_bins_seed17.csv.")
