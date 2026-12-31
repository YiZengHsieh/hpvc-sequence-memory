"""E9: 20-way one-shot classification of handwritten characters from pen trajectories (Omniglot,
standard 20 runs). Hyper-parameters are chosen on the background alphabets only."""
from common import *
import glob, hashlib, itertools
from numba import njit, prange
from PIL import Image
from pvc.similarity import *
from pvc.baselines import dtw, lev, lcs_dp
from pvc.data import wilson
D = f"{ROOT}/data"
def strokes(f):
    S, c = [], []
    for l in open(f):
        l = l.strip()
        if l == "START": continue
        if l == "BREAK": S.append(np.array(c)); c = []; continue
        c.append([float(v) for v in l.split(",")[:2]])
    return [s for s in S if len(s)]
def resample(s, step):
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(s, axis=0).T))]
    n = max(2, int(round(d[-1] / step)) + 1); t = np.linspace(0, d[-1], n)
    return np.c_[np.interp(t, d, s[:, 0]), np.interp(t, d, s[:, 1])]
def norm(S):
    A = np.vstack(S); lo, hi = A.min(0), A.max(0); k = max((hi - lo).max(), 1); return [(s - (lo + hi) / 2) / k for s in S]
def symbols(S, nd, grid, step):
    """direction x coarse location; the last symbol marks a pen lift"""
    o = []
    for s in norm(S):
        r = resample(s, step); v = np.diff(r, axis=0); c = (r[1:] + r[:-1]) / 2
        a = np.round(np.arctan2(v[:, 1], v[:, 0]) / (2 * np.pi / nd)).astype(int) % nd
        g = np.clip(((c + .5) * grid).astype(int), 0, grid - 1)
        o += list(a + nd * (g[:, 0] * grid + g[:, 1])) + [nd * grid * grid]
    return np.array(o[:-1] or [0])
def traj(S): return np.vstack([resample(s, .05) for s in norm(S)])
def points(im): p = np.argwhere(im).astype(float); return p - p.mean(0)
def mhd(a, b):
    d = np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1)); return max(d.min(1).mean(), d.min(0).mean())
def lib(S, M): W, L = library(S, M); return masks(W), L
bg = {}
for f in sorted(glob.glob(f"{D}/x_strokes_background/strokes_background/*/*/*.txt")): bg.setdefault(f.split("/")[-3], {}).setdefault(f.split("/")[-2], []).append(f)
rng = np.random.default_rng(9); trials = []
for a in sorted(bg):                                    # one validation run per background alphabet
    cs = sorted(bg[a]); 
    if len(cs) < 20: continue
    cs = rng.choice(cs, 20, False); u, v = rng.choice(20, 2, False)
    trials.append(([strokes(bg[a][c][u]) for c in cs], [strokes(bg[a][c][v]) for c in cs]))
val = []
for nd, gr, st in itertools.product((6, 8, 12), (1, 2, 3, 4, 5), (.03, .05, .1)):
    h = n = 0; M = nd * gr * gr + 1
    for A, B in trials:
        Q, L = lib([symbols(s, nd, gr, st) for s in A], M)
        for i, s in enumerate(B): h += elastic(Q, symbols(s, nd, gr, st), L).argmax() == i; n += 1
    val.append(dict(nd=nd, grid=gr, step=st, acc=h / n))
best = max(val, key=lambda r: r["acc"]); nd, gr, st = best["nd"], best["grid"], best["step"]; M = nd * gr * gr + 1; print(len(trials), best)
sha = lambda f: hashlib.md5(np.array(Image.open(f).convert("1")).tobytes()).hexdigest()
ev = {sha(f): f for f in glob.glob(f"{D}/x_images_evaluation/images_evaluation/*/*/*.png")}
hits, lens, per = {}, [], []
for r in range(1, 21):
    base = f"{D}/x_all_runs/"; pr = [l.split() for l in open(f"{base}run{r:02d}/class_labels.txt")]
    tr = sorted({b for _, b in pr}); load = lambda p: ev[sha(base + p)]; sf = lambda p: strokes(load(p).replace("x_images_evaluation/images_evaluation", "x_strokes_evaluation/strokes_evaluation").replace(".png", ".txt"))
    im = lambda p: ~np.array(Image.open(base + p).convert("1"))
    S = [sf(b) for b in tr]; Y = [symbols(s, nd, gr, st) for s in S]; Q, L = lib(Y, M); T = [traj(s) for s in S]; I = [im(b) for b in tr]; P = [points(i) for i in I]; lens += list(L)
    F = np.stack([i.ravel() / np.linalg.norm(i) for i in I]); run = {}
    for a, b in pr:
        s = sf(a); q = symbols(s, nd, gr, st); t = traj(s); x = im(a); pt = points(x); g = tr.index(b); pv = place_value_all(Q, q, L)
        sc = {"PV column (original)": pv, "HPVC aligned": aligned_all(Q, q, L), "HPVC elastic": elastic(Q, q, L), "HPVC adaptive": adaptive(Q, q, L),
              "Edit distance (list)": [-lev(q, y, False) / max(len(q), len(y)) for y in Y],
              "DTW on trajectories": [-dtw(np.sqrt(((t[:, None] - u[None]) ** 2).sum(-1))) / (len(t) + len(u)) for u in T],
              "Pixel cosine": F @ (x.ravel() / np.linalg.norm(x)), "Modified Hausdorff": [-mhd(pt, p) for p in P]}
        for k, v in sc.items(): v = np.asarray(v); run[k] = run.get(k, 0) + (rng.choice(np.flatnonzero(v >= v.max() - 1e-12)) == g)
    for k, v in run.items(): hits[k] = hits.get(k, 0) + v
    per.append(run)
save("e09", dict(val=val, best=best, runs=per, hits=hits, n=400, ci={k: wilson(v, 400) for k, v in hits.items()}, meanlen=np.mean(lens), nval=len(trials) * 20)); print({k: v / 400 for k, v in hits.items()}, np.mean(lens))
