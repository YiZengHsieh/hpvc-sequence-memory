"""E6: retrieval of random sequences under substitution, insertion/deletion and mixed errors."""
from retrieval import *
import pandas as pd
rows, M, L, N, C = [], 8, 48, 500, 200
for seed in range(int(sys.argv[1]) if len(sys.argv) > 1 else 5):
    rng = np.random.default_rng(600 + seed); S = [rng.integers(0, M, L) for _ in range(N)]; b = Bench(S, M)
    for ch, f in {"sub": lambda e: (e, 0, 0), "indel": lambda e: (0, e / 2, e / 2), "mixed": lambda e: (e / 3,) * 3}.items():
        for e in (0, .05, .1, .2, .3, .4, .5, .6):
            hit = dict.fromkeys(ORDER, 0)
            for i in rng.integers(0, N, C):
                for k, v in b.scores(corrupt(S[i], M, *f(e), rng)).items(): hit[k] += argmax_unique(v, rng) == i
            rows += [dict(seed=seed, channel=ch, e=e, method=k, acc=v / C) for k, v in hit.items()]
save("e06", dict(rows=rows, M=M, L=L, N=N, C=C)); print(pd.DataFrame(rows).pivot_table(index=["channel", "method"], columns="e", values="acc").round(3).to_string())
