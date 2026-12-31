"""E8: the letter experiment of the original model, repeated with a defined noise channel."""
from common import *
import matplotlib; matplotlib.use("Agg")
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path
from pvc.similarity import *
from pvc.data import wilson
def glyph(ch, scale=1., dx=0, dy=0, n=50):
    p = TextPath((0, 0), ch, size=40, prop=FontProperties(family="DejaVu Sans", weight="bold")); e = p.get_extents()
    v = (p.vertices - [(e.x0 + e.x1) / 2, (e.y0 + e.y1) / 2]) * scale + [n / 2 + dx, n / 2 + dy]
    g = np.stack(np.meshgrid(np.arange(n) + .5, n - .5 - np.arange(n)), -1).reshape(-1, 2)
    im = np.zeros(n * n, bool)
    for poly in Path(v, p.codes).to_polygons(): im ^= Path(poly).contains_points(g)
    return im.reshape(n, n)
def seq(im):  # 2x2 blocks -> 16 basic units, raster order
    b = im.astype(int); return (b[::2, ::2] * 8 + b[::2, 1::2] * 4 + b[1::2, ::2] * 2 + b[1::2, 1::2]).ravel()
def runs(s, cap=3):  # at most `cap` repetitions of one unit (rule proposed with the original model)
    out = []
    for c in s:
        if len(out) < cap or any(x != c for x in out[-cap:]): out.append(c)
    return np.array(out)
A = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"; I = np.stack([glyph(c) for c in A]); X = I.reshape(26, -1) * 2. - 1
S = [seq(i) for i in I]; W, L = library(S, 16); Q = masks(W); PI = np.linalg.pinv(X)
H = lambda v: X.T @ (X @ v) / 26 - v          # Hebbian weights without self-coupling, low-rank form
P = lambda v: PI @ (X @ v)                    # pseudo-inverse (projection) weights
def settle(J, x):
    for _ in range(20):
        y = np.where(J(x) >= 0, 1., -1.)
        if (y == x).all(): break
        x = y
    return (X @ x).argmax()
def mhn(x):
    a = 8 * (X @ x) / 2500 * 26; a = np.exp(a - a.max()); return (X @ (a / a.sum() @ X)).argmax()
rng = np.random.default_rng(8); R, rows = 40, []
for p in (0, .1, .2, .3, .4, .45, .48, .5):
    hit = {}
    for r in range(R):
        for i in range(26):
            f = rng.random((50, 50)) < p; im = I[i] ^ f; q = seq(im); x = im.ravel() * 2. - 1
            pv = place_value_all(Q, q, L)
            for k, v in {"PV column (original)": rng.choice(np.flatnonzero(pv >= pv.max() - 1e-12)), "HPVC aligned": aligned_all(Q, q, L).argmax(), "HPVC elastic": elastic(Q, q, L).argmax(), "HPVC adaptive": adaptive(Q, q, L).argmax(),
                         "Hopfield (Hebb)": settle(H, x), "Hopfield (pseudo-inv.)": settle(P, x), "Modern Hopfield": mhn(x), "Pixel nearest neighbour": (X @ x).argmax()}.items(): hit[k] = hit.get(k, 0) + (v == i)
    rows += [dict(p=p, method=k, k=v, n=26 * R, ci=wilson(v, 26 * R)) for k, v in hit.items()]
geo = []
Sr = [runs(s) for s in S]; Wr, Lr = library(Sr, 16); Qr = masks(Wr)
for sc in (1., .9, .8, .7):
    for sh in (0, 1, 2, 3):
        hit, n = {}, 0
        for dx in {-sh, 0, sh}:
            for dy in {-sh, 0, sh}:
                for i, c in enumerate(A):
                    im = glyph(c, sc, dx, dy); q = seq(im); qr = runs(q); n += 1; pv = place_value_all(Q, q, L)
                    for k, v in {"PV column (original)": rng.choice(np.flatnonzero(pv >= pv.max() - 1e-12)), "HPVC aligned": aligned_all(Q, q, L).argmax(), "HPVC elastic": elastic(Q, q, L).argmax(), "HPVC adaptive": adaptive(Q, q, L).argmax(), "HPVC elastic, run cap": elastic(Qr, qr, Lr).argmax(), "Pixel nearest neighbour": (X @ (im.ravel() * 2. - 1)).argmax()}.items(): hit[k] = hit.get(k, 0) + (v == i)
        geo += [dict(scale=sc, shift=sh, method=k, k=v, n=n) for k, v in hit.items()]
np.savez_compressed(f"{ROOT}/results/e08_letters.npz", I=I)
save("e08", dict(rows=rows, geo=geo)); import pandas as pd
q = pd.DataFrame(rows); q["a"] = q.k / q.n; print(q.pivot(index="method", columns="p", values="a").round(3).to_string()); g = pd.DataFrame(geo); g["a"] = g.k / g.n; print(g.pivot_table(index="method", columns=["scale", "shift"], values="a").round(2).to_string())
