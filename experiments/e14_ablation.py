"""E14: ablation of the read-out, digit-read errors and library size."""
from retrieval import *
from pvc.data import melodies
import pandas as pd
d, M = melodies(); S = sum(d.values(), []); N = len(S); W, L = library(S, M); Q = masks(W); rows = []
def acc(v, i, rng): return argmax_unique(v, rng) == i
for seed in range(3):
    rng = np.random.default_rng(1400 + seed); cue = [(i, corrupt(S[i], M, .1, .1, .1, rng)) for i in rng.permutation(N)]
    var = {"Full: elastic, 2LCS/(|q|+L)": lambda Q, q: elastic(Q, q, L), "Normalised by |q| only": lambda Q, q: lcs_all(Q, q, L), "Normalised by L only": lambda Q, q: lcs_all(Q, q, L) / L,
           "Uniform digits, no alignment": lambda Q, q: aligned_all(Q, q, L) / (len(q) + L), "Uniform digits, offset band 2": lambda Q, q: vote_all(Q, q, L, 2) / (len(q) + L), "Place-value digits (original)": lambda Q, q: place_value_all(Q, q, L),
           "Adaptive choice of read-out": lambda Q, q: adaptive(Q, q, L)}
    for k, f in var.items(): rows.append(dict(kind="readout", seed=seed, x=0, method=k, acc=np.mean([acc(f(Q, q), i, rng) for i, q in cue])))
    # independent digit-read errors in every stored mask
    for r in (0, .001, .003, .01, .02, .05, .1):
        F = np.zeros_like(Q); val = np.zeros_like(Q)
        for n in range(N):
            for u in range(-(-L[n] // 32)): val[n, :, u] = (1 << min(32, int(L[n]) - 32 * u)) - 1
        for b in range(32): F |= (rng.random(Q.shape) < r).astype(np.uint64) << np.uint64(b)
        for k, f in (("HPVC elastic", lambda q: elastic(Q ^ (F & val), q, L)), ("HPVC aligned", lambda q: aligned_all(Q ^ (F & val), q, L)), ("PV column (original)", lambda q: place_value_all(Q ^ (F & val), q, L))):
            rows.append(dict(kind="digit", seed=seed, x=r, method=k, acc=np.mean([acc(f(q), i, rng) for i, q in cue])))
    # library size, random sequences
    for n in (100, 1000, 10000, 50000):
        A = rng.integers(0, 8, (n, 48)); w, l = library(A, 8); qq = masks(w)
        for e in (.3, .45, .6):
            c = rng.integers(0, n, 200); rows.append(dict(kind="size", seed=seed, x=n, method=f"{e:.2f}", acc=np.mean([acc(elastic(qq, corrupt(A[i], 8, e / 3, e / 3, e / 3, rng), l), i, rng) for i in c])))
save("e14", rows); d = pd.DataFrame(rows); print(d.groupby(["kind", "method", "x"]).acc.agg(["mean", "std"]).round(3).to_string())
