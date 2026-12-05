"""Exact (unsmoothed) aggregate data for Figure 3 and Supplementary Figure S2 from the locked predictions.
Usage: build_fig3_data.py NEW_RUN_DIR ANALYSES_OUT_DIR FIGURE_DATA_DIR
Writes identifier-free curve vertices and calibration bins only."""
import sys
from pathlib import Path
import pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve

run, ana, out = (Path(a) for a in sys.argv[1:4])
rows_roc, rows_pr = [], []
for m in ["G_CLS", "G_ABMIL", "T_ABMIL"]:
    d = pd.read_parquet(run / "predictions" / m / "test_17.parquet")
    y = (d.birads.astype(int) >= 4).astype(int).to_numpy()
    p = d.p_ge4.to_numpy()
    fpr, tpr, _ = roc_curve(y, p, drop_intermediate=False)
    rows_roc += [{"model_id": m, "fpr": a, "sensitivity": b} for a, b in zip(fpr, tpr)]
    prec, rec, _ = precision_recall_curve(y, p)
    rows_pr += [{"model_id": m, "recall": a, "precision": b} for a, b in zip(rec, prec)]
pd.DataFrame(rows_roc).to_csv(out / "figure3_roc_seed17.csv", index=False)
pd.DataFrame(rows_pr).to_csv(out / "figure3_pr_seed17.csv", index=False)
met = pd.read_csv(ana / "figure3_metrics_seed17_ci.csv")
met = met.rename(columns={"auroc": "AUROC_seed17", "ap": "AP_seed17"})
met["n_test_breasts"], met["n_positive_reference"], met["prevalence"], met["seed"] = 2000, 99, 99 / 2000, 17
met.to_csv(out / "figure3_metrics_seed17.csv", index=False)
bins = pd.read_csv(ana / "figure3_calibration_bins_three_seeds.csv")
bins[bins.seed == 17].to_csv(out / "figure3_calibration_bins_seed17.csv", index=False)
bins.to_csv(out / "figureS2_calibration_bins_three_seeds.csv", index=False)
print("ROC vertices", len(rows_roc), "PR vertices", len(rows_pr))
