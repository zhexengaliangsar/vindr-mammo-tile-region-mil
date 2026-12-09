"""Aggregate data for Figure 2 (paired AUROC differences) and Figure 4 (confusion matrices, seed 17).

Reads the row-level predictions of the analysis notebook (set VINDR_RESULTS_DIR to its run folder) and writes
figure_data/figure2_paired_comparisons.csv and figure_data/confusion_seed17.csv. The Figure 3 data (exact ROC/PR
vertices, calibration bins and their bootstrap intervals) come from scripts/build_fig3_data.py and are not written here.
"""
from pathlib import Path
import os
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
if "VINDR_RESULTS_DIR" not in os.environ:
    raise SystemExit("Set VINDR_RESULTS_DIR to the run folder written by the notebook (it holds the row-level predictions).")
RESULTS = Path(os.environ["VINDR_RESULTS_DIR"])
OUT = ROOT / "figure_data"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = ["G_CLS", "G_ABMIL", "T_ABMIL"]
SEED = 17
LABELS = np.arange(1, 6)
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
confusion_rows = []

for model in MODELS:
    frame = PRED[model]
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
