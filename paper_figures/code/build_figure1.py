"""Figure 1: schematic of the two separately trained models (synthetic drawing, no patient data).

All text is placed as separate vector text objects. After layout, the script measures every label and checks that it
lies inside its box with equal padding, keeps a clear gap to frames, arrows, drawings and other labels, and raises an
error otherwise.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle, Polygon
from matplotlib.transforms import Bbox

OUT = Path(__file__).resolve().parents[1] / "figures"
INK, MUTED, LINE = "#17232c", "#3f4a52", "#58646e"
TILE, REGION = "#1f6f8b", "#b5541b"
W, H = 200, 90                  # data units; 25 units per inch in both directions
FS_TITLE, FS_BOX, FS_BODY, FS_NOTE = 8.4, 7.4, 6.8, 6.8
PAD = 1.6                       # inner padding of boxes and minimum clearance (data units)
GAP = 0.9                       # minimum clearance between unrelated elements

# column layout shared by both rows (x positions in data units)
X_IMG = (6.0, 28.0)
X_ENC = (32.5, 59.5)
X_FEAT = (65.0, 91.0)
C_VEC = 108.0                   # centre of the feature matrix and its label
X_PROJ = (125.0, 147.0)
C_ATT = 160.0                   # centre of the attention bars and their label
X_HEAD = (173.5, 197.0)


def breast(cx, cy, w, h, n=80):
    t = np.linspace(-np.pi / 2, np.pi / 2, n)
    return np.column_stack([np.r_[cx, cx + w * np.cos(t), cx], np.r_[cy - h, cy + h * np.sin(t), cy + h]])


def inside(px, py, cx, cy, w, h):
    return px >= cx and ((px - cx) / w) ** 2 + ((py - cy) / h) ** 2 <= 1


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": False,
                         "mathtext.fontset": "dejavusans"})
    fig = plt.figure(figsize=(W / 25, (H + 8) / 25))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(-8, H); ax.axis("off")

    texts = []        # (artist, container rect or None, tag)
    obstacles = []    # (Bbox in data units, tag)

    def rect_obstacle(x0, y0, x1, y1, tag):
        obstacles.append((Bbox([[x0, y0], [x1, y1]]), tag))

    def box(x, yc, h, title, body):
        x0, x1 = x
        ax.add_patch(Rectangle((x0, yc - h / 2), x1 - x0, h, facecolor="white", edgecolor=LINE, linewidth=0.9))
        t = ax.text((x0 + x1) / 2, 0, title, ha="center", va="top", fontsize=FS_BOX, color=INK, fontweight="bold", linespacing=1.15)
        b = ax.text((x0 + x1) / 2, 0, body, ha="center", va="top", fontsize=FS_BODY, color=MUTED, linespacing=1.2)
        texts.append((t, (x0, yc - h / 2, x1, yc + h / 2), "box"))
        texts.append((b, (x0, yc - h / 2, x1, yc + h / 2), "box"))
        return t, b, yc

    def arrow(x0, x1, y):
        ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=7, linewidth=0.9, color=LINE, shrinkA=0, shrinkB=0))
        rect_obstacle(x0, y - 0.8, x1, y + 0.8, "arrow")

    def note(xc, ytop, text):
        t = ax.text(xc, ytop, text, ha="center", va="top", fontsize=FS_NOTE, color=MUTED, linespacing=1.2)
        texts.append((t, None, "note"))
        return t

    def vectors(xc, y, color):
        x = xc - 6.0
        for c in range(5):
            for r in range(6):
                ax.add_patch(Rectangle((x + c * 2.5, y + r * 1.3), 2.0, 1.15, facecolor=color,
                                       alpha=0.25 + 0.65 * ((c * 3 + r * 5) % 7) / 7, edgecolor="none"))
        rect_obstacle(x, y, x + 12.0, y + 7.65, "matrix")
        return x, x + 12.0

    def attention(xc, y, color):
        x = xc - 6.0
        for c, a in enumerate([0.15, 0.55, 0.95, 0.3, 0.2, 0.7]):
            ax.add_patch(Rectangle((x + c * 2.1, y), 1.5, 7.0 * a, facecolor=color, edgecolor="none"))
        ax.plot([x - 0.4, x + 12.4], [y, y], color=LINE, linewidth=0.6)
        rect_obstacle(x - 0.4, y, x + 12.4, y + 7.0 * 0.95, "bars")
        return x - 0.4, x + 12.4

    rows = [("T_ABMIL: tile bag", TILE, 55), ("G_ABMIL: region bag", REGION, 10)]
    for title, col, y0 in rows:
        ax.add_patch(Rectangle((1, y0 - 7), W - 2, 41, facecolor="none", edgecolor=col, linewidth=1.1))
        t = ax.text(3.2, y0 + 30.3, title, fontsize=FS_TITLE, color=col, fontweight="bold", va="center")
        r = ax.text(W - 3.2, y0 + 30.3, "head trained for this model only", fontsize=FS_NOTE, color=MUTED, va="center", ha="right", style="italic")
        texts += [(t, (1, y0 - 7, W - 1, y0 + 34), "frame"), (r, (1, y0 - 7, W - 1, y0 + 34), "frame")]

    boxes = []
    # ---- tile row
    y0 = 55; yc = y0 + 13
    ax.add_patch(Rectangle((X_IMG[0], y0 + 1.5), 22, 23, facecolor="#f3f4f5", edgecolor=LINE, linewidth=0.8))
    ax.add_patch(Polygon(breast(X_IMG[0] + 0.3, y0 + 13, 16, 10.8), closed=True, facecolor="#c8ced3", edgecolor="#8b949b", linewidth=0.7))
    for i in range(5):
        for j in range(5):
            x, y = X_IMG[0] + 0.3 + i * 3.3, y0 + 2.2 + j * 3.3
            if inside(x + 3.3, y + 3.3, X_IMG[0] + 0.3, y0 + 13, 16, 10.8):
                ax.add_patch(Rectangle((x, y), 6.6, 6.6, fill=False, edgecolor=TILE, linewidth=0.45, alpha=0.8))
    ax.add_patch(Rectangle((X_IMG[0] + 3.6, y0 + 8.8), 6.6, 6.6, fill=False, edgecolor=TILE, linewidth=1.6))
    rect_obstacle(X_IMG[0], y0 + 1.5, X_IMG[1], y0 + 24.5, "image")
    note(sum(X_IMG) / 2, y0 + 0.4, "224 px tiles, stride 112\n(0.15 mm/px)")
    arrow(X_IMG[1] + 0.5, X_ENC[0], yc)
    boxes.append(box(X_ENC, yc, 18, "DINOv2 ViT-S/14\n(frozen)", "per tile: 16 × 16\ntokens × 384"))
    arrow(X_ENC[1] + 0.5, X_FEAT[0], yc)
    boxes.append(box(X_FEAT, yc, 18, "Tile feature", "mean patch token,\n384 per tile"))
    m0, m1 = vectors(C_VEC, yc - 4, TILE)
    arrow(X_FEAT[1] + 0.5, m0 - 0.6, yc)
    note(C_VEC, yc - 5.4, "$N_t \\times 384$\n(mean $N_t$ = 47)")

    # ---- region row
    y0 = 10; yc = y0 + 13
    cx0, cy0, bw, bh = X_IMG[0] + 5.6, y0 + 13, 12.5, 10.0
    ax.add_patch(Rectangle((X_IMG[0], y0 + 2), 22, 22, facecolor="#22272b", edgecolor=LINE, linewidth=0.8))
    ax.add_patch(Polygon(breast(cx0, cy0, bw, bh), closed=True, facecolor="#c8ced3", edgecolor="#8b949b", linewidth=0.7))
    g = 22 / 8
    for i in range(8):
        for j in range(8):
            x, y = X_IMG[0] + i * g, y0 + 2 + j * g
            frac = np.mean([inside(x + (a + .5) * g / 4, y + (b + .5) * g / 4, cx0, cy0, bw, bh) for a in range(4) for b in range(4)])
            if frac >= 0.25:
                ax.add_patch(Rectangle((x, y), g, g, facecolor=REGION, alpha=0.35, edgecolor="none"))
                ax.add_patch(Rectangle((x, y), g, g, fill=False, edgecolor=REGION, linewidth=0.6))
            else:
                ax.add_patch(Rectangle((x, y), g, g, fill=False, edgecolor="#5b5e61", linewidth=0.4))
    rect_obstacle(X_IMG[0], y0 + 2, X_IMG[1], y0 + 24, "image")
    note(sum(X_IMG) / 2, y0 + 0.9, "518 px canvas,\n8 × 8 cells")
    arrow(X_IMG[1] + 0.5, X_ENC[0], yc)
    boxes.append(box(X_ENC, yc, 18, "DINOv2 ViT-S/14\n(frozen)", "per view: 37 × 37\ntokens × 384"))
    arrow(X_ENC[1] + 0.5, X_FEAT[0], yc)
    boxes.append(box(X_FEAT, yc, 18, "Region feature", "tokens averaged\ninto 8 × 8 cells"))
    m0, m1 = vectors(C_VEC, yc - 4, REGION)
    arrow(X_FEAT[1] + 0.5, m0 - 0.6, yc)
    note(C_VEC, yc - 5.4, "$N_r \\times 384$\n(mean $N_r$ = 20 of 64)")

    # ---- head: same design, separate weights
    for (title, col, y0) in rows:
        yc = y0 + 13
        arrow(C_VEC + 6.6, X_PROJ[0], yc)
        boxes.append(box(X_PROJ, yc, 18, "Projection", "$N \\times 384$ to\n$N \\times 256$"))
        a0, a1 = attention(C_ATT, yc - 3.5, col)
        arrow(X_PROJ[1] + 0.5, a0 - 0.6, yc)
        note(C_ATT, yc - 5.0, "gated attention\nwithin each view")
        arrow(a1 + 0.6, X_HEAD[0], yc)
        boxes.append(box(X_HEAD, yc, 24, "CC + MLO", "view features\naveraged (256),\nordinal output\nP(BI-RADS 1–5)"))
    foot = ax.text(W / 2, -1.6, "Both models use the same frozen encoder weights. Projection, attention, view embeddings, trunk and cut-points are trained\n"
                   "separately for each model, and the features of the two models are never combined.",
                   ha="center", va="top", fontsize=FS_NOTE, color=MUTED, style="italic", linespacing=1.2)
    texts.append((foot, None, "foot"))

    # ---- vertical layout of box text: title + body centred as one block with equal top and bottom padding
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = ax.transData.inverted()

    def dbox(artist):
        return Bbox(inv.transform(artist.get_window_extent(rend)))

    for t, b, yc in boxes:
        ht, hb = dbox(t).height, dbox(b).height
        gap = 1.4
        top = yc + (ht + gap + hb) / 2
        t.set_y(top); b.set_y(top - ht - gap)
    fig.canvas.draw()

    # ---- checks
    problems = []
    box_rects = {}
    for art, cont, tag in texts:
        bb = dbox(art)
        if cont is not None and tag == "box":
            x0, y0, x1, y1 = cont
            box_rects.setdefault(cont, []).append(bb)
            if bb.x0 < x0 + PAD or bb.x1 > x1 - PAD or bb.y0 < y0 + PAD or bb.y1 > y1 - PAD:
                problems.append(f"text '{art.get_text()[:25]}' too close to its box frame: {bb.bounds} in {cont}")
        if cont is not None and tag == "frame":
            x0, y0, x1, y1 = cont
            if bb.x0 < x0 + 1.0 or bb.x1 > x1 - 1.0 or bb.y1 > y1 - 1.0:
                problems.append(f"row title '{art.get_text()[:25]}' touches the row frame")
        if tag in ("note", "foot"):
            for ob, otag in obstacles:
                if bb.overlaps(Bbox([[ob.x0 - GAP, ob.y0 - GAP], [ob.x1 + GAP, ob.y1 + GAP]])):
                    problems.append(f"note '{art.get_text()[:25]}' touches {otag} {np.round(ob.bounds, 1)}")
            for cont2 in set(c for _, c, tg in texts if tg == "box"):
                x0, y0, x1, y1 = cont2
                if bb.overlaps(Bbox([[x0 - 2 * GAP, y0 - GAP], [x1 + 2 * GAP, y1 + GAP]])):
                    problems.append(f"note '{art.get_text()[:25]}' too close to box {cont2}")
            if tag == "note":
                if bb.x0 < 1 + 2 * GAP or bb.x1 > W - 1 - 2 * GAP:
                    problems.append(f"note '{art.get_text()[:25]}' too close to the left or right row frame")
                for y0r in (55, 10):
                    if y0r - 7 <= bb.y0 <= y0r + 34 and bb.y0 < y0r - 7 + GAP:
                        problems.append(f"note '{art.get_text()[:25]}' touches the bottom of its row frame")
    all_bbs = [(dbox(a), a.get_text()[:20]) for a, _, _ in texts]
    for i in range(len(all_bbs)):
        for j in range(i + 1, len(all_bbs)):
            a, b = all_bbs[i][0], all_bbs[j][0]
            if a.overlaps(Bbox([[b.x0 - 0.3, b.y0 - 0.3], [b.x1 + 0.3, b.y1 + 0.3]])):
                problems.append(f"labels overlap: '{all_bbs[i][1]}' / '{all_bbs[j][1]}'")
    if problems:
        raise SystemExit("Figure 1 layout check failed:\n" + "\n".join(problems))

    fig.savefig(OUT / "figure1.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT / "figure1.png", dpi=320, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("Figure 1 written; layout check passed")


if __name__ == "__main__":
    main()
