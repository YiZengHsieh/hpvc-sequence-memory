"""E13: single-thread run time of the read-outs."""
from common import *
import numba
from pvc.similarity import *
from pvc.baselines import *
from pvc.data import pad_np
rng = np.random.default_rng(13); M = 16; rows = []
def clock(f, rep=5):
    f(); t = []
    for _ in range(rep): a = time.perf_counter(); f(); t.append(time.perf_counter() - a)
    return np.median(t)
@numba.njit
def dp_all(q, S, L):
    o = np.zeros(len(L), np.int64)
    for n in range(len(L)): o[n] = lcs_dp(q, S[n, :L[n]])
    return o
for Ln in (32, 64, 128, 256, 512, 1024, 2048):
    N = 200; S = [rng.integers(0, M, Ln) for _ in range(N)]; W, L = library(S, M); Q = masks(W); P, _ = pad_np(S); q = rng.integers(0, M, Ln)
    for k, f in {"HPVC elastic": lambda: lcs_all(Q, q, L), "HPVC aligned": lambda: aligned_all(Q, q, L), "LCS, dynamic programming": lambda: dp_all(q, P, L), "Edit distance (list)": lambda: lev_all(q, P, L), "DTW": lambda: dtw_sym_all(q, P, L)}.items():
        rows.append(dict(kind="len", L=Ln, method=k, us=clock(f, 3) / N * 1e6))
for N in (100, 1000, 10000, 50000):
    Ln = 64; S = rng.integers(0, M, (N, Ln)); W, L = library(S, M); Q = masks(W); q = S[0]
    for k, f in {"HPVC elastic": lambda: lcs_all(Q, q, L), "HPVC aligned": lambda: aligned_all(Q, q, L), "LCS, dynamic programming": lambda: dp_all(q, S, L), "Edit distance (list)": lambda: lev_all(q, S, L), "DTW": lambda: dtw_sym_all(q, S, L)}.items():
        rows.append(dict(kind="N", N=N, method=k, ms=clock(f, 3) * 1e3))
assert (lcs_all(Q, q, L) == dp_all(q, S, L)).all()
save("e13", rows); import pandas as pd; d = pd.DataFrame(rows); print(d[d.kind == "len"].pivot(index="method", columns="L", values="us").round(2).to_string()); print(d[d.kind == "N"].pivot(index="method", columns="N", values="ms").round(3).to_string())
