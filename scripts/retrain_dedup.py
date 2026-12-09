"""Duplicate-aware retraining.

Reuses the frozen DINOv2 feature cache of the locked run and the exact head, loss, optimiser, early stopping and
calibration of 02_train_evaluate_tile_region_mil.ipynb. Only the development partitions change:
every study that belongs to a near-identical study pair crossing partitions is removed from fit/validation/calibration
(its copy stays where it is), and of a pair inside one development partition only the first study is kept.
The official test set is evaluated in full (minus the second member of the within-test pair) and on the reduced test set.

For each test set the results also hold the primary contrast T_ABMIL - G_ABMIL of the locked predictions and the paired
change of the retrained contrast against it, both on the same bootstrap replicates.

Usage: retrain_dedup.py SHARDS_DIR RUN_DIR DUP_STUDY_PAIRS_CSV OUT_DIR [--seeds 17,42,2026] [--models ...]
Writes aggregate results (dedup_retraining_results.json, runs.csv) and per-run test predictions (pred_<model>_<seed>.parquet,
local only) to OUT_DIR; checkpoints are kept in memory only. --reproduce keeps the original partitions (on the GPU of the
locked run it reproduces the locked predictions); --check-locked scores the locked checkpoints with these bags and exits."""
import argparse, json, math, random, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata

ap = argparse.ArgumentParser()
ap.add_argument("shards"); ap.add_argument("run"); ap.add_argument("pairs"); ap.add_argument("out")
ap.add_argument("--seeds", default="17,42,2026")
ap.add_argument("--models", default="G_CLS,G_ABMIL,T_ABMIL,T_MEAN,T_ABMIL_CE,T_ABMIL_CC,T_ABMIL_MLO")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--check-locked", action="store_true", help="score the locked checkpoints with these bags and exit")
ap.add_argument("--reproduce", action="store_true", help="keep the original partitions (check against the locked run)")
args = ap.parse_args()
SHARDS, RUN, OUT = Path(args.shards), Path(args.run), Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [int(s) for s in args.seeds.split(",")]
MODELS = args.models.split(",")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cfg = json.loads((RUN / "config.json").read_text())["config"]
SPECS = cfg["models"]
HIDDEN, DROPOUT, IDROP = cfg["hidden"], cfg["dropout"], cfg["instance_drop"]
LR, WD, BATCH, EPOCHS, PATIENCE = cfg["lr"], cfg["weight_decay"], cfg["batch"], cfg["max_epochs"], cfg["patience"]
FG, POWER, NREG = cfg["min_instance_fg"], cfg["class_weighting"]["power"], cfg["region_grid"] ** 2

# ------------------------------------------------------------------ cohort and duplicate-aware partitions
cohort = pd.read_csv(RUN / "cohort_manifest.csv")
cohort = cohort[cohort.qc_status == "included"].reset_index(drop=True)
part_of = cohort.groupby("study_id").partition.first()
pairs = pd.read_csv(args.pairs).rename(columns={"sa": "study_id_a", "sb": "study_id_b"})  # notebook Section 12.6 uses sa/sb
pairs = pairs[pairs.study_id_a.isin(part_of.index) & pairs.study_id_b.isin(part_of.index)]
drop_dev, drop_test_second, contaminated_test = set(), set(), set()
for r in pairs.itertuples():
    a, b = sorted([r.study_id_a, r.study_id_b])
    pa, pb = part_of[a], part_of[b]
    if pa == "test" and pb == "test":
        drop_test_second.add(b)
    elif pa == "test" or pb == "test":
        dev = b if pa == "test" else a
        drop_dev.add(dev)                       # the development copy of a test study leaves training entirely
        contaminated_test.add(a if pa == "test" else b)
    elif pa != pb:
        drop_dev.add(a if pa in {"validation", "calibration"} else b)  # keep the fit member, drop the val/cal member
    else:
        drop_dev.add(b)                         # duplicate inside one development partition: keep one study
new_part = cohort.partition.copy()
if args.reproduce:
    drop_dev = set()
new_part[cohort.study_id.isin(drop_dev)] = "excluded_duplicate"
cohort["partition_dedup"] = new_part
design = {"pairs": int(len(pairs)), "dev_studies_removed": len(drop_dev),
          "removed_by_partition": cohort[cohort.study_id.isin(drop_dev)].groupby("partition").study_id.nunique().to_dict(),
          "test_studies_with_dev_copy": len(contaminated_test), "test_second_copies": len(drop_test_second),
          "breasts_by_new_partition": cohort.partition_dedup.value_counts().to_dict(),
          "positives_by_new_partition": cohort[cohort.birads >= 4].partition_dedup.value_counts().to_dict()}
print(json.dumps(design, indent=1))

# ------------------------------------------------------------------ bags from the frozen feature cache
slot = {}
for i, r in enumerate(cohort.itertuples()):
    slot[r.cc_image_id] = (i, 0)
    slot[r.mlo_image_id] = (i, 1)
names = sorted(p.name for p in SHARDS.glob("images_*.npz"))
max_t, dim = 1, None
for n in names:
    with np.load(SHARDS / n) as z:
        max_t = max(max_t, int(np.diff(z["tile_offsets"]).max())); dim = z["tile_feat"].shape[1]
N = len(cohort)
X = {"global": np.zeros((N, 2, 1, 2 * dim), np.float16), "region": np.zeros((N, 2, NREG, dim), np.float16), "tile": np.zeros((N, 2, max_t, dim), np.float16)}
M = {"global": np.zeros((N, 2, 1), bool), "region": np.zeros((N, 2, NREG), bool), "tile": np.zeros((N, 2, max_t), bool)}
seen = 0
for n in names:
    with np.load(SHARDS / n) as z:
        off = z["tile_offsets"]
        for j, iid in enumerate(z["ids"].astype(str)):
            if iid not in slot:
                continue
            b, v = slot[iid]; seen += 1
            X["global"][b, v, 0] = np.concatenate([z["global_cls"][j], z["global_mean"][j]]); M["global"][b, v, 0] = True
            X["region"][b, v] = z["region_feat"][j]
            M["region"][b, v] = z["region_fg"][j].astype(np.float32) >= FG
            if not M["region"][b, v].any():
                M["region"][b, v, int(np.argmax(z["region_fg"][j]))] = True
            k = off[j + 1] - off[j]
            X["tile"][b, v, :k] = z["tile_feat"][off[j]:off[j + 1]]; M["tile"][b, v, :k] = True
assert seen == 2 * N, (seen, 2 * N)
TX = {k: torch.from_numpy(v).to(DEVICE) for k, v in X.items()}
TM = {k: torch.from_numpy(v).to(DEVICE) for k, v in M.items()}
y_all = cohort.birads.to_numpy(int) - 1
YT = torch.from_numpy(y_all).long().to(DEVICE)
idx = {p: np.flatnonzero(cohort.partition_dedup.to_numpy() == p) for p in ["fit", "validation", "calibration", "test"]}
counts = np.bincount(y_all[idx["fit"]], minlength=5).astype(float)
cw = counts ** (-POWER); cw /= np.average(cw, weights=counts)
CW = torch.as_tensor(cw, dtype=torch.float32, device=DEVICE)
design["class_weights"] = cw.tolist(); design["fit_counts"] = counts.tolist()


# ------------------------------------------------------------------ model, loss and helpers (identical to the notebook)
class MILHead(nn.Module):
    def __init__(self, in_dim, pool, loss, hidden=HIDDEN, dropout=DROPOUT, n_classes=5):
        super().__init__()
        self.pool, self.loss = pool, loss
        self.proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
        if pool == "attention":
            self.att_v, self.att_u, self.att_w = nn.Linear(hidden, hidden // 2), nn.Linear(hidden, hidden // 2), nn.Linear(hidden // 2, 1)
        self.view_embedding = nn.Embedding(2, hidden)
        self.trunk = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout))
        if loss == "ordinal":
            self.score = nn.Linear(hidden, 1)
            self.cut_first = nn.Parameter(torch.tensor(1.0)); self.cut_gaps = nn.Parameter(torch.full((n_classes - 2,), 0.5))
        else:
            self.score = nn.Linear(hidden, n_classes)

    def cutpoints(self):
        return torch.cat([self.cut_first.view(1), self.cut_first + torch.cumsum(F.softplus(self.cut_gaps) + 1e-3, 0)])

    def forward(self, x, inst_mask, view_mask):
        valid = inst_mask & view_mask[:, :, None]; has = valid.any(-1)
        h = self.proj(torch.where(valid[..., None], x, torch.zeros_like(x)))
        if self.pool == "attention":
            s = self.att_w(torch.tanh(self.att_v(h)) * torch.sigmoid(self.att_u(h))).squeeze(-1)
            a = torch.softmax(s.masked_fill(~valid, -1e4), -1) * valid
            a = a / a.sum(-1, keepdim=True).clamp_min(1e-8)
        else:
            a = valid.float() / valid.float().sum(-1, keepdim=True).clamp_min(1)
        v = (a.unsqueeze(-1) * h).sum(2) + self.view_embedding.weight[None]
        w = has.float().unsqueeze(-1)
        out = self.score(self.trunk((v * w).sum(1) / w.sum(1).clamp_min(1)))
        if self.loss == "ordinal":
            out = out - self.cutpoints()[None, :]
        return out, a


def probs_t(raw, loss, T=1.0):
    if loss == "ordinal":
        gt = torch.sigmoid(raw / T)
        return (torch.cat([torch.ones_like(gt[:, :1]), gt], 1) - torch.cat([gt, torch.zeros_like(gt[:, :1])], 1)).clamp_min(1e-7)
    return torch.softmax(raw / T, -1)


def nll(raw, y, loss, T=1.0):
    return -torch.log(probs_t(raw, loss, T).gather(1, y[:, None]).squeeze(1).clamp_min(1e-7))


def wnll(raw, y, loss):
    return (nll(raw, y, loss) * CW.to(raw.device)[y.to(raw.device)]).mean()


def vmask(spec, n):
    vm = torch.ones((n, 2), dtype=torch.bool, device=DEVICE)
    if spec["views"] == "CC": vm[:, 1] = False
    elif spec["views"] == "MLO": vm[:, 0] = False
    return vm


def predict(model, spec, ii_np):
    model.eval(); outs = []
    with torch.inference_mode():
        for st in range(0, len(ii_np), 512):
            ii = torch.as_tensor(ii_np[st:st + 512], device=DEVICE)
            outs.append(model(TX[spec["rep"]][ii].float(), TM[spec["rep"]][ii], vmask(spec, len(ii)))[0].float().cpu())
    return torch.cat(outs)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True


def train(mid, seed):
    spec = SPECS[mid]; seed_all(seed)
    model = MILHead(X[spec["rep"]].shape[-1], spec["pool"], spec["loss"]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", patience=4, factor=0.5, min_lr=1e-6)
    best, best_ep, stale, best_state = np.inf, -1, 0, None
    rep, fit, val = spec["rep"], idx["fit"], idx["validation"]
    for epoch in range(EPOCHS):
        if stale >= PATIENCE: break
        model.train()
        order = np.random.default_rng(seed * 1000 + epoch).permutation(fit)
        gen = torch.Generator(device=DEVICE).manual_seed(seed * 1000 + epoch)
        for st in range(0, len(order), BATCH):
            ii = torch.as_tensor(order[st:st + BATCH], device=DEVICE)
            xx, im, vm = TX[rep][ii].float(), TM[rep][ii], vmask(spec, len(ii))
            if IDROP > 0 and im.shape[-1] > 1:
                keep = im & (torch.rand(im.shape, device=DEVICE, generator=gen) >= IDROP)
                im = torch.where(~keep.any(-1, keepdim=True), im, keep)
            loss = wnll(model(xx, im, vm)[0], YT[ii], spec["loss"])
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        v = float(wnll(predict(model, spec, val), torch.as_tensor(y_all[val]), spec["loss"]))
        sch.step(v)
        if v < best - 1e-6:
            best, best_ep, stale = v, epoch, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            stale += 1
    model.load_state_dict(best_state)
    return model, best_ep + 1, best


def temp_fit(raw, yy, loss):
    yt = torch.as_tensor(yy)
    r = minimize_scalar(lambda lt: float(nll(raw.double(), yt, loss, math.exp(lt)).mean()), bounds=(-3, 3), method="bounded")
    return float(math.exp(r.x))


def fast_auc(yb, s):
    yb = np.asarray(yb, bool); n1 = yb.sum(); n0 = len(yb) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(s); return float((r[yb].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


if args.check_locked:
    test_ix = idx["test"]
    bid = cohort.iloc[test_ix].breast_id.to_numpy()
    for mid in MODELS:
        for s in SEEDS:
            spec = SPECS[mid]
            m = MILHead(X[spec["rep"]].shape[-1], spec["pool"], spec["loss"]).to(DEVICE)
            m.load_state_dict(torch.load(RUN / "checkpoints" / mid / str(s) / "best.pt", map_location=DEVICE, weights_only=False)["model"])
            T = json.loads((RUN / "calibration" / mid / f"{s}.json").read_text())["temperature"]
            q = probs_t(predict(m, spec, test_ix), spec["loss"], T)[:, 3:].sum(1).numpy()
            L = pd.read_parquet(RUN / "predictions" / mid / f"test_{s}.parquet").set_index("breast_id").loc[bid].p_ge4.to_numpy()
            print(f"locked {mid}/{s}: max |dp| = {np.abs(q - L).max():.2e}", flush=True)
    raise SystemExit
# ------------------------------------------------------------------ train, calibrate, predict
test_ix = idx["test"]
test_frame = cohort.iloc[test_ix][["study_id", "breast_id", "birads"]].reset_index(drop=True)
scores, runs = {}, []
for mid in MODELS:
    for s in SEEDS:
        t0 = time.perf_counter()
        model, ep, vbest = train(mid, s)
        spec = SPECS[mid]
        raw_c = predict(model, spec, idx["calibration"])
        T = temp_fit(raw_c, y_all[idx["calibration"]], spec["loss"])
        pt = probs_t(predict(model, spec, test_ix), spec["loss"], T).numpy()
        scores[mid, s] = pt
        runs.append({"model": mid, "seed": s, "best_epoch": ep, "val_wnll": vbest, "temperature": T, "seconds": time.perf_counter() - t0})
        pd.DataFrame(pt, columns=[f"p{k}" for k in range(1, 6)]).assign(breast_id=test_frame.breast_id).to_parquet(OUT / f"pred_{mid}_{s}.parquet")
        lk = RUN / "predictions" / mid / f"test_{s}.parquet"
        if lk.exists():
            L = pd.read_parquet(lk).set_index("breast_id").loc[test_frame.breast_id]
            q = pt[:, 3:].sum(1); runs[-1]["max_abs_diff_vs_locked"] = float(np.abs(q - L.p_ge4.to_numpy()).max())
            runs[-1]["auroc_locked"] = fast_auc(L.birads.to_numpy() >= 4, L.p_ge4.to_numpy()); runs[-1]["auroc_this"] = fast_auc(test_frame.birads.to_numpy() >= 4, q)
            print("  vs locked:", runs[-1]["max_abs_diff_vs_locked"], runs[-1]["auroc_locked"], runs[-1]["auroc_this"])
        print(f"{mid}/{s}: epoch {ep}, val wNLL {vbest:.4f}, T {T:.3f}, {time.perf_counter() - t0:.0f}s", flush=True)
pd.DataFrame(runs).to_csv(OUT / "runs.csv", index=False)

# ------------------------------------------------------------------ evaluation: full test (dedup second copy) and reduced test
yb = (test_frame.birads.to_numpy() >= 4)
st = test_frame.study_id.to_numpy()
sets = {"test_full": ~np.isin(st, list(drop_test_second)),
        "test_reduced": ~np.isin(st, list(drop_test_second | contaminated_test))}

LOCKED = {(m, s): pd.read_parquet(RUN / "predictions" / m / f"test_{s}.parquet").set_index("breast_id")
          .loc[test_frame.breast_id].p_ge4.to_numpy() for m in ["T_ABMIL", "G_ABMIL"] for s in SEEDS}
rng = np.random.default_rng(2026 + 977)
res = {"design": design, "runs": runs, "sets": {}}
for name, keep in sets.items():
    rows = np.flatnonzero(keep); u = np.unique(st[rows]); by = {c: rows[st[rows] == c] for c in u}
    boots = [np.concatenate([by[c] for c in rng.choice(u, len(u))]) for _ in range(args.boot)]
    S = {(m, s): scores[m, s][:, 3:].sum(1) for m in MODELS for s in SEEDS}
    ma = lambda m, ii: float(np.mean([fast_auc(yb[ii], S[m, s][ii]) for s in SEEDS]))
    per = {m: {"auroc": ma(m, rows), "ci": list(np.quantile([ma(m, ii) for ii in boots], [.025, .975]))} for m in MODELS}
    comps = {}
    for a, b in [("T_ABMIL", "G_ABMIL"), ("T_ABMIL", "G_CLS"), ("G_ABMIL", "G_CLS"), ("T_ABMIL", "T_MEAN"), ("T_ABMIL", "T_ABMIL_CE"), ("T_ABMIL", "T_ABMIL_CC"), ("T_ABMIL", "T_ABMIL_MLO")]:
        if a in MODELS and b in MODELS:
            d = [ma(a, ii) - ma(b, ii) for ii in boots]
            comps[f"{a} - {b}"] = {"delta": ma(a, rows) - ma(b, rows), "ci": list(np.quantile(d, [.025, .975])), "share_positive": float(np.mean(np.array(d) > 0))}
    res["sets"][name] = {"studies": int(len(u)), "breasts": int(len(rows)), "positives": int(yb[rows].sum()), "per_model": per, "comparisons": comps}
    # Primary contrast of the locked predictions and the paired change of the retrained contrast against it,
    # both on the bootstrap replicates above.
    primary = lambda P, ii: float(np.mean([fast_auc(yb[ii], P["T_ABMIL", s][ii]) for s in SEEDS])
                                  - np.mean([fast_auc(yb[ii], P["G_ABMIL", s][ii]) for s in SEEDS]))
    this = np.array([primary(S, ii) for ii in boots])
    locked = np.array([primary(LOCKED, ii) for ii in boots])
    res["sets"][name]["primary_locked"] = {"delta": primary(LOCKED, rows), "ci": list(np.quantile(locked, [.025, .975]))}
    res["sets"][name]["change_vs_locked"] = {"delta": primary(S, rows) - primary(LOCKED, rows),
                                             "ci": list(np.quantile(this - locked, [.025, .975]))}
(OUT / "dedup_retraining_results.json").write_text(json.dumps(res, indent=1, default=float))
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_model"} for k, v in res["sets"].items()}, indent=1, default=float))
