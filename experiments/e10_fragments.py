"""E10: locating short, corrupted fragments in a stored chloroplast genome (301 segments of 512 nt)."""
from common import *
from pvc.similarity import *
from pvc.baselines import lev_all
from pvc.data import dna, corrupt, pad_np
import pandas as pd
G, M = dna(); S = [G[i:i + 512] for i in range(0, len(G) - 511, 512)]; N = len(S); W, L = library(S, M); Q = masks(W); P, _ = pad_np(S); K = 8
code = lambda s: sum(s[i:len(s) - K + 1 + i] * 4 ** (K - 1 - i) for i in range(K))
ix = [set(code(s)) for s in S]; rows = []
for seed in range(3):
    rng = np.random.default_rng(1000 + seed)
    for c in (16, 32, 64, 128):
        for e in (0, .05, .1, .15, .2, .3):
            hit, C = {}, 200
            for _ in range(C):
                i, o = rng.integers(N), rng.integers(512 - c + 1); q = corrupt(S[i][o:o + c], M, e / 3, e / 3, e / 3, rng)
                km = code(q) if len(q) >= K else []
                sc = {"HPVC vote, band 0": vote_all(Q, q, L, 0), "HPVC vote, band 1": vote_all(Q, q, L, 1), "HPVC elastic": lcs_all(Q, q, L), "PV column (original)": place_value_all(Q, q, L),
                      "8-mer index": np.array([sum(int(k) in x for k in km) for x in ix]), "Fitting edit distance (list)": -lev_all(q, P, L, True)}
                for k, v in sc.items(): hit[k] = hit.get(k, 0) + (rng.choice(np.flatnonzero(v >= v.max() - 1e-12)) == i)
            rows += [dict(seed=seed, c=c, e=e, method=k, acc=v / C) for k, v in hit.items()]
save("e10", dict(rows=rows, N=N)); print(pd.DataFrame(rows).pivot_table(index=["c", "method"], columns="e", values="acc").round(3).to_string())
