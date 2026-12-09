"""Post hoc analyses from saved predictions (no retraining): calibration of all seeds, Figure 3 intervals, paired
localization differences and instance geometry.
Usage: analyses.py RUN_DIR OUT_DIR
Writes only aggregate results."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

run_dir, out = (Path(a) for a in sys.argv[1:3])
out.mkdir(parents=True, exist_ok=True)
SEEDS = [17, 42, 2026]
EXTRA = [1, 7, 123, 314, 777, 1001, 2718]
B = 2000
R = {}


def auc(y, s):
    y = np.asarray(y, bool); n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ci(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]


def load(run, m, s, extra=False):
    p = run / ("revision/predictions" if extra else "predictions") / m / f"test_{s}.parquet"
    return pd.read_parquet(p)


base = load(run_dir, "T_ABMIL", 17)[["study_id", "breast_id", "birads"]].reset_index(drop=True)
y5 = base.birads.astype(int).to_numpy()
y = (y5 >= 4).astype(int)
studies = base.study_id.to_numpy()
uniq, inv = np.unique(studies, return_inverse=True)
rows_of = [np.flatnonzero(inv == k) for k in range(len(uniq))]
rng = np.random.default_rng(20261127)
BOOT = [np.concatenate([rows_of[k] for k in rng.integers(0, len(uniq), len(uniq))]) for _ in range(B)]


def aligned(run, m, s, extra=False):
    d = load(run, m, s, extra).set_index("breast_id").loc[base.breast_id]
    return d.reset_index()


q = lambda s: {k: float(s.quantile(v)) for k, v in [("p05", .05), ("median", .5), ("p95", .95)]}
inst = pd.read_csv(run_dir / "data" / "instance_counts.csv").set_index("image_id")


# ---------------------------------------------------------------- 1. Calibration across seeds
def cal_metrics(yy, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    brier = float(np.mean((p - yy) ** 2))
    lp = np.log(p / (1 - p))
    slope = float(LogisticRegression(C=1e6, max_iter=2000).fit(lp[:, None], yy).coef_[0, 0]) if 0 < yy.sum() < len(yy) else np.nan
    citl = float(p.mean() - yy.mean())
    edges = np.quantile(p, np.linspace(0, 1, 11))
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, 9)
    ece = float(sum((b == k).mean() * abs(p[b == k].mean() - yy[b == k].mean()) for k in range(10) if (b == k).any()))
    return {"brier": brier, "slope": slope, "citl": citl, "ece": ece}


cal_rows, cal_ci = [], {}
for m in ["G_CLS", "G_ABMIL", "T_ABMIL"]:
    for s in SEEDS + EXTRA:
        p = aligned(run_dir, m, s, extra=s in EXTRA).p_ge4.to_numpy()
        cal_rows.append({"model": m, "seed": s, "locked": s in SEEDS, **cal_metrics(y, p)})
    P3 = [aligned(run_dir, m, s).p_ge4.to_numpy() for s in SEEDS]
    boot = {k: [] for k in ["brier", "slope", "citl", "ece"]}
    for ii in BOOT[:1000]:
        mm = [cal_metrics(y[ii], p[ii]) for p in P3]
        for k in boot:
            boot[k].append(np.mean([x[k] for x in mm]))
    cal_ci[m] = {k: ci(v) for k, v in boot.items()}
cal = pd.DataFrame(cal_rows)
cal.to_csv(out / "calibration_all_seeds.csv", index=False)
R["calibration"] = {"three_seed_mean": cal[cal.locked].groupby("model")[["brier", "slope", "citl", "ece"]].mean().to_dict("index"),
                    "three_seed_ci": cal_ci,
                    "ten_seed_mean": cal.groupby("model")[["brier", "slope", "citl", "ece"]].mean().to_dict("index"),
                    "ten_seed_range": {m: {k: [float(g_[k].min()), float(g_[k].max())] for k in ["brier", "slope", "citl", "ece"]} for m, g_ in cal.groupby("model")}}
# Pooled calibration curve for the three locked seeds: decile bins per seed, observed fraction with study bootstrap CI.
curve_rows = []
for m in ["G_CLS", "G_ABMIL", "T_ABMIL"]:
    for s in SEEDS:
        p = aligned(run_dir, m, s).p_ge4.to_numpy()
        edges = np.quantile(p, np.linspace(0, 1, 11))
        b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, 9)
        for k in range(10):
            sel = b == k
            obs_b = []
            for ii in BOOT[:1000]:
                w = sel[ii]
                if w.any():
                    obs_b.append(y[ii][w].mean())
            curve_rows.append({"model_id": m, "seed": s, "bin_index": k + 1, "n": int(sel.sum()), "mean_predicted_probability": float(p[sel].mean()),
                               "observed_positive_fraction": float(y[sel].mean()), "observed_ci_lo": ci(obs_b)[0], "observed_ci_hi": ci(obs_b)[1]})
pd.DataFrame(curve_rows).to_csv(out / "figure3_calibration_bins_three_seeds.csv", index=False)

# Seed-17 discrimination with study-cluster CIs (for Figure 3 legend).
fig3 = {}
for m in ["G_CLS", "G_ABMIL", "T_ABMIL"]:
    p = aligned(run_dir, m, 17).p_ge4.to_numpy()
    from sklearn.metrics import average_precision_score
    a_b = [auc(y[ii], p[ii]) for ii in BOOT]
    ap_b = [average_precision_score(y[ii], p[ii]) for ii in BOOT[:1000]]
    fig3[m] = {"auroc": auc(y, p), "auroc_ci": ci(a_b), "ap": float(average_precision_score(y, p)), "ap_ci": ci(ap_b)}
R["figure3_seed17"] = fig3
pd.DataFrame([{"model_id": m, **{k: (v if not isinstance(v, list) else None) for k, v in d.items()}, "auroc_lo": d["auroc_ci"][0], "auroc_hi": d["auroc_ci"][1], "ap_lo": d["ap_ci"][0], "ap_hi": d["ap_ci"][1]} for m, d in fig3.items()]).drop(columns=["auroc_ci", "ap_ci"], errors="ignore").to_csv(out / "figure3_metrics_seed17_ci.csv", index=False)

# ---------------------------------------------------------------- 2. Paired localization differences
loc = pd.read_csv(run_dir / "metrics" / "localization_per_image.csv")
per = loc.groupby(["image_id", "study_id", "model_id", "lesion_type", "box_size"])[["hit1", "hit3", "chance1", "n_instances"]].mean().reset_index()
wide = per.pivot_table(index=["image_id", "study_id", "lesion_type", "box_size"], columns="model_id", values=["hit1", "hit3", "chance1", "n_instances"]).reset_index()
wide.columns = ["_".join(c).strip("_") for c in wide.columns]
loc_rows = []
for name, sub in [("all", wide)] + [(f"type={t}", wide[wide.lesion_type == t]) for t in ["calcification", "mass"]] + [(f"size={z}", wide[wide.box_size == z]) for z in ["small", "larger"]]:
    st = sub.study_id.to_numpy(); u = np.unique(st); by = {c: np.flatnonzero(st == c) for c in u}
    lr = np.random.default_rng(7)
    res = {"stratum": name, "images": int(len(sub)), "studies": int(len(u))}
    for k in ["hit1", "hit3", "chance1"]:
        dif = (sub[f"{k}_T_ABMIL"] - sub[f"{k}_G_ABMIL"]).to_numpy()
        bs = [dif[np.concatenate([by[c] for c in lr.choice(u, len(u))])].mean() for _ in range(B)]
        res[f"{k}_T"], res[f"{k}_G"], res[f"{k}_diff"], res[f"{k}_diff_ci"] = float(sub[f"{k}_T_ABMIL"].mean()), float(sub[f"{k}_G_ABMIL"].mean()), float(dif.mean()), ci(bs)
    exc = ((sub.hit1_T_ABMIL - sub.chance1_T_ABMIL) - (sub.hit1_G_ABMIL - sub.chance1_G_ABMIL)).to_numpy()
    bs = [exc[np.concatenate([by[c] for c in lr.choice(u, len(u))])].mean() for _ in range(B)]
    res["excess_diff"], res["excess_diff_ci"] = float(exc.mean()), ci(bs)
    res["instances_T"], res["instances_G"] = float(sub.n_instances_T_ABMIL.mean()), float(sub.n_instances_G_ABMIL.mean())
    loc_rows.append(res)
R["localization_paired"] = loc_rows
# Physical instance size: tile side fixed at 33.6 mm; region side from the canvas scale of each image.
R["instance_size_mm"] = {"tile_side_mm": 224 * 0.15,
                         "region_side_mm": q(  # pitch of the 8 x 8 region grid (518/8 canvas pixels)
                         (518 / 8) * 0.15 / inst.global_scale)}

(out / "analyses.json").write_text(json.dumps(R, indent=1, default=float))
print(f"Wrote aggregate analysis outputs to {out.resolve()}")
