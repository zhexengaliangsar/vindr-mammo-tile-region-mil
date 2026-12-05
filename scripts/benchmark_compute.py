"""Identical-condition compute benchmark of T_ABMIL and G_ABMIL (reviewer comment 9).

Both pipelines run on the same GPU, software and test breasts, at batch size one, with half-precision encoding as in the
locked run. For every breast and repetition the two models run in random order. Per breast we record end-to-end time
(PNG read and decode -> breast mask -> instances -> encoder -> head -> calibrated probabilities), encoder time, number of
encoder inputs and peak allocated GPU memory. Preprocessing functions are copied verbatim from
02_train_evaluate_tile_region_mil.ipynb.

Usage: benchmark_compute.py PNG_ROOT RUN_DIR HUB_DIR OUT_DIR [--n 200] [--reps 5] [--seed 17]
PNG_ROOT is searched recursively for <image_id>.png. Writes benchmark_summary.json and benchmark_per_breast.csv
(the CSV holds no identifiers: breasts are numbered 0..n-1)."""
import argparse, io, json, math, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from scipy import ndimage

ap = argparse.ArgumentParser()
ap.add_argument("png_root"); ap.add_argument("run"); ap.add_argument("hub"); ap.add_argument("out")
ap.add_argument("--n", type=int, default=200); ap.add_argument("--reps", type=int, default=5); ap.add_argument("--seed", type=int, default=17)
args = ap.parse_args()
RUN, OUT = Path(args.run), Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda")
cfg = json.loads((RUN / "config.json").read_text())["config"]
GLOBAL_SIZE, REGION_GRID, TILE_SIZE, TILE_STRIDE = 518, 8, 224, 112
MIN_INSTANCE_FG, MAX_TILES, PATCH, BS_TILE = 0.25, 128, 14, 128
GRID_TOKENS = GLOBAL_SIZE // PATCH
HIDDEN, DROPOUT = cfg["hidden"], cfg["dropout"]

# ---------------------------------------------------------------- preprocessing (verbatim from the notebook)
def read_gray_png(payload):
    with Image.open(io.BytesIO(payload)) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def foreground(gray):
    h, w = gray.shape
    s = min(1.0, 512 / max(h, w))
    small = np.asarray(Image.fromarray(gray).resize((max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.BILINEAR), np.float32)
    fallback = ((0, 0, w, h), np.ones(small.shape, bool), s, False)
    v = small[small > 0]
    if v.size < 16 or v.max() - v.min() < 1:
        return fallback
    lab, n = ndimage.label(ndimage.binary_closing(small > max(1, np.percentile(v, 99) * 0.02), iterations=2))
    if not n:
        return fallback
    count = np.bincount(lab.ravel()); count[0] = 0
    mask = ndimage.binary_fill_holes(lab == count.argmax())
    if mask.sum() < 0.005 * mask.size:
        return fallback
    yy, xx = np.where(mask)
    x0, x1 = int(xx.min() / s), min(w, int(math.ceil((xx.max() + 1) / s)))
    y0, y1 = int(yy.min() / s), min(h, int(math.ceil((yy.max() + 1) / s)))
    mx, my = max(2, round(0.02 * (x1 - x0))), max(2, round(0.02 * (y1 - y0)))
    return (max(0, x0 - mx), max(0, y0 - my), min(w, x1 + mx), min(h, y1 + my)), mask, s, True


def mask_fraction(mask, s, x0, y0, x1, y1):
    a, b = int(y0 * s), max(int(y0 * s) + 1, int(math.ceil(y1 * s)))
    c, d = int(x0 * s), max(int(x0 * s) + 1, int(math.ceil(x1 * s)))
    part = mask[a:b, c:d]
    return float(part.mean()) if part.size else 0.0


def grid_starts(lo, hi, limit):
    if hi - lo <= TILE_SIZE:
        return [max(0, min(lo, limit - TILE_SIZE))]
    starts = list(range(lo, hi - TILE_SIZE + 1, TILE_STRIDE))
    if starts[-1] != hi - TILE_SIZE:
        starts.append(hi - TILE_SIZE)
    return starts


def make_tiles(gray, box, mask, s):
    h, w = gray.shape
    x0, y0, x1, y1 = box
    coords, fg = [], []
    for ty in grid_starts(y0, y1, h):
        for tx in grid_starts(x0, x1, w):
            coords.append((tx, ty, min(w, tx + TILE_SIZE), min(h, ty + TILE_SIZE)))
            fg.append(mask_fraction(mask, s, *coords[-1]))
    coords, fg = np.asarray(coords, np.int32), np.asarray(fg, np.float32)
    keep = np.flatnonzero(fg >= MIN_INSTANCE_FG)
    if keep.size == 0:
        keep = np.array([int(fg.argmax())])
    if keep.size > MAX_TILES:
        keep = np.sort(keep[np.argsort(-fg[keep], kind="stable")[:MAX_TILES]])
    tiles = np.zeros((len(keep), TILE_SIZE, TILE_SIZE), np.uint8)
    for j, k in enumerate(keep):
        a, b, c, d = coords[k]
        tiles[j, : d - b, : c - a] = gray[b:d, a:c]
    return tiles


def bin_edges(n_in, n_out):
    return [(math.floor(i * n_in / n_out), math.ceil((i + 1) * n_in / n_out)) for i in range(n_out)]


REGION_EDGES = bin_edges(GRID_TOKENS, REGION_GRID)


def make_global(gray, box, mask, s):
    x0, y0, x1, y1 = box
    crop = gray[y0:y1, x0:x1]
    ch, cw = crop.shape
    scale = min(GLOBAL_SIZE / cw, GLOBAL_SIZE / ch)
    nw, nh = max(1, round(cw * scale)), max(1, round(ch * scale))
    ox, oy = (GLOBAL_SIZE - nw) // 2, (GLOBAL_SIZE - nh) // 2
    canvas = np.zeros((GLOBAL_SIZE, GLOBAL_SIZE), np.uint8)
    canvas[oy : oy + nh, ox : ox + nw] = np.asarray(Image.fromarray(crop).resize((nw, nh), Image.Resampling.LANCZOS))
    mcrop = mask[int(y0 * s) : max(int(y0 * s) + 1, int(math.ceil(y1 * s))), int(x0 * s) : max(int(x0 * s) + 1, int(math.ceil(x1 * s)))]
    mcanvas = np.zeros((GLOBAL_SIZE, GLOBAL_SIZE), np.float32)
    mcanvas[oy : oy + nh, ox : ox + nw] = np.asarray(Image.fromarray(mcrop.astype(np.uint8) * 255).resize((nw, nh), Image.Resampling.NEAREST)) / 255
    patch_fg = mcanvas.reshape(GRID_TOKENS, PATCH, GRID_TOKENS, PATCH).mean((1, 3))
    region_fg = np.array([[patch_fg[ra:rb, ca:cb].mean() for (ca, cb) in REGION_EDGES] for (ra, rb) in REGION_EDGES], np.float32)
    return canvas, region_fg.reshape(-1)


# ---------------------------------------------------------------- encoder and head (as in the notebook)
torch.hub.set_dir(args.hub)
encoder = torch.hub.load("facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8", "dinov2_vits14", trust_repo=True).to(DEVICE).eval()
MEAN_T = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD_T = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)


def encode_uint8(batch):
    x = torch.as_tensor(batch).to(DEVICE, non_blocking=True).float().div_(255).unsqueeze(1).expand(-1, 3, -1, -1)
    x = (x - MEAN_T) / STD_T
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
        out = encoder.forward_features(x)
    return out["x_norm_clstoken"].float(), out["x_norm_patchtokens"].float()


class MILHead(nn.Module):
    def __init__(self, in_dim, hidden=HIDDEN, dropout=DROPOUT, n_classes=5):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
        self.att_v, self.att_u, self.att_w = nn.Linear(hidden, hidden // 2), nn.Linear(hidden, hidden // 2), nn.Linear(hidden // 2, 1)
        self.view_embedding = nn.Embedding(2, hidden)
        self.trunk = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout))
        self.score = nn.Linear(hidden, 1)
        self.cut_first = nn.Parameter(torch.tensor(1.0))
        self.cut_gaps = nn.Parameter(torch.full((n_classes - 2,), 0.5))

    def cutpoints(self):
        return torch.cat([self.cut_first.view(1), self.cut_first + torch.cumsum(F.softplus(self.cut_gaps) + 1e-3, 0)])

    def forward(self, x, valid):
        h = self.proj(torch.where(valid[..., None], x, torch.zeros_like(x)))
        s = self.att_w(torch.tanh(self.att_v(h)) * torch.sigmoid(self.att_u(h))).squeeze(-1)
        a = torch.softmax(s.masked_fill(~valid, -1e4), -1) * valid
        a = a / a.sum(-1, keepdim=True).clamp_min(1e-8)
        v = (a.unsqueeze(-1) * h).sum(2) + self.view_embedding.weight[None]
        return self.score(self.trunk(v.mean(1))) - self.cutpoints()[None, :]


heads, temps = {}, {}
for m in ["T_ABMIL", "G_ABMIL"]:
    ck = torch.load(RUN / "checkpoints" / m / str(args.seed) / "best.pt", map_location=DEVICE, weights_only=False)
    heads[m] = MILHead(384).to(DEVICE).eval()
    heads[m].load_state_dict(ck["model"])
    temps[m] = json.loads((RUN / "calibration" / m / f"{args.seed}.json").read_text())["temperature"]


def run(m, paths):
    """One breast, end to end. Returns (total_s, encoder_s, encoder_inputs, peak_bytes, p_ge4)."""
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter(); enc, n_in, feats = 0.0, 0, []
    for p in paths:
        gray = read_gray_png(Path(p).read_bytes())
        box, mask, s, _ = foreground(gray)
        if m == "T_ABMIL":
            tiles = make_tiles(gray, box, mask, s); n_in += len(tiles)
            torch.cuda.synchronize(); te = time.perf_counter()
            f = torch.cat([encode_uint8(tiles[i : i + BS_TILE])[1].mean(1) for i in range(0, len(tiles), BS_TILE)])
            torch.cuda.synchronize(); enc += time.perf_counter() - te
            feats.append((f, torch.ones(len(f), dtype=torch.bool, device=DEVICE)))
        else:
            canvas, rfg = make_global(gray, box, mask, s); n_in += 1
            torch.cuda.synchronize(); te = time.perf_counter()
            _, pt = encode_uint8(canvas[None])
            grid = pt.transpose(1, 2).reshape(1, 384, GRID_TOKENS, GRID_TOKENS)
            f = F.adaptive_avg_pool2d(grid, REGION_GRID).flatten(2).transpose(1, 2)[0]
            torch.cuda.synchronize(); enc += time.perf_counter() - te
            keep = torch.as_tensor(rfg >= MIN_INSTANCE_FG, device=DEVICE)
            if not keep.any():
                keep[int(np.argmax(rfg))] = True
            feats.append((f, keep))
    n = max(len(f) for f, _ in feats)
    x = torch.zeros((1, 2, n, 384), device=DEVICE); valid = torch.zeros((1, 2, n), dtype=torch.bool, device=DEVICE)
    for v, (f, k) in enumerate(feats):
        x[0, v, : len(f)] = f; valid[0, v, : len(f)] = k
    with torch.inference_mode():
        p_ge4 = torch.sigmoid(heads[m](x, valid)[:, 2] / temps[m])
    p = float(p_ge4.cpu())
    torch.cuda.synchronize()
    return time.perf_counter() - t0, enc, n_in, torch.cuda.max_memory_allocated(), p


# ---------------------------------------------------------------- sample, warm up, measure
cohort = pd.read_csv(RUN / "cohort_manifest.csv")
test = cohort[(cohort.qc_status == "included") & (cohort.partition == "test")].reset_index(drop=True)
rng = np.random.default_rng(20261127)
test = test.iloc[np.sort(rng.choice(len(test), min(args.n, len(test)), replace=False))].reset_index(drop=True)
index = {p.stem: p for p in Path(args.png_root).rglob("*.png")}
paths = [(index[r.cc_image_id], index[r.mlo_image_id]) for r in test.itertuples()]
for m in heads:
    for k in range(3):
        run(m, paths[k])
rows = []
for b, pp in enumerate(paths):
    for r in range(args.reps):
        for m in rng.permutation(list(heads)):
            tot, enc, n_in, peak, p = run(m, pp)
            rows.append({"breast": b, "rep": r, "model": m, "total_ms": 1000 * tot, "encoder_ms": 1000 * enc, "encoder_inputs": n_in, "peak_gib": peak / 2**30, "p_ge4": p})
df = pd.DataFrame(rows)
df.drop(columns="p_ge4").to_csv(OUT / "benchmark_per_breast.csv", index=False)
per = df.groupby(["breast", "model"])[["total_ms", "encoder_ms", "encoder_inputs", "peak_gib"]].median().reset_index()
wide = per.pivot(index="breast", columns="model")
ratio = (wide["total_ms"]["T_ABMIL"] / wide["total_ms"]["G_ABMIL"]).to_numpy()
boot = [np.median(ratio[rng.integers(0, len(ratio), len(ratio))]) for _ in range(2000)]
q = lambda v, k: float(np.percentile(v, k))
summary = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "n_breasts": len(paths), "reps": args.reps, "seed": args.seed,
           "models": {m: {k: {"median": q(g[k], 50), "q25": q(g[k], 25), "q75": q(g[k], 75), "p95": q(g[k], 95), "mean": float(g[k].mean())}
                          for k in ["total_ms", "encoder_ms", "encoder_inputs", "peak_gib"]} for m, g in per.groupby("model")},
           "within_breast_cv_total": {m: float((g.groupby("breast").total_ms.std() / g.groupby("breast").total_ms.mean()).median()) for m, g in df.groupby("model")},
           "ratio_T_over_G_total_median": float(np.median(ratio)), "ratio_ci": [q(boot, 2.5), q(boot, 97.5)],
           "max_abs_diff_vs_locked_p_ge4": {}}
for m in heads:
    locked = pd.read_parquet(RUN / "predictions" / m / f"test_{args.seed}.parquet").set_index("breast_id").p_ge4
    mine = df[df.model == m].groupby("breast").p_ge4.mean().to_numpy()
    summary["max_abs_diff_vs_locked_p_ge4"][m] = float(np.abs(mine - locked.loc[test.breast_id].to_numpy()).max())
(OUT / "benchmark_summary.json").write_text(json.dumps(summary, indent=1))
print(f"Wrote benchmark_summary.json and benchmark_per_breast.csv to {OUT.resolve()}")
