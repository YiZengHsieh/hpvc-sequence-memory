"""E7: retrieval of real chorale melodies from corrupted queries, with trained classifiers."""
from retrieval import *
from pvc.data import melodies
import pandas as pd
d, M = melodies(); S = sum(d.values(), []); N = len(S); rows, tm = [], []
b = Bench(S, M); LV = [0, .1, .2, .3, .4, .5, .6]
for seed in range(3):
    rng = np.random.default_rng(700 + seed); nets = {}
    for n, c, k in (("LSTM classifier", LSTM, {}), ("Transformer classifier", Transformer, {})):
        t = time.time(); net, T, cv = train_classifier(c, S, M, seed, **k); nets[n] = (net, T); tm.append(dict(method=n, seed=seed, s=time.time() - t, curve=cv))
    for e in LV:
        idx = rng.permutation(N); qs = [corrupt(S[i], M, e / 2, e / 4, e / 4, rng) for i in idx]; hit = {}
        for i, q in zip(idx, qs):
            for k, v in b.scores(q).items(): hit.setdefault(k, []).append(argmax_unique(v, rng) == i)
        for k, (net, T) in nets.items():
            with torch.no_grad(): hit[k] = (net_pool(net, pad(qs, M, T), M).argmax(1).numpy() == idx).tolist()
        rows += [dict(seed=seed, e=e, method=k, k=int(np.sum(v)), n=N) for k, v in hit.items()]
save("e07", dict(rows=rows, time=tm, N=N, M=M)); q = pd.DataFrame(rows); q["acc"] = q.k / q.n; print(q.pivot_table(index="method", columns="e", values="acc").round(3).to_string())
