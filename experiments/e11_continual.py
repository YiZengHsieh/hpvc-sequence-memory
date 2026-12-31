"""E11: sequential storage of chorale melodies: five tasks of 16 melodies, recall of all earlier tasks."""
from common import *
import torch
from pvc.data import melodies
from pvc.similarity import SuffixPredictor
from pvc.baselines import NGramLM
from pvc.nets import *
d, M = melodies(); A = [s[:48] for s in sum(d.values(), []) if len(s) >= 48]; K, Z, CUE = 5, 16, 8; rows, tm = [], []
def gen(pred, S):
    o = []
    for s in S:
        y = list(s[:CUE])
        while len(y) < len(s): y.append(int(np.argmax(pred(y))))
        o.append(y)
    return np.array(o)
for seed in range(3):
    rng = np.random.default_rng(1100 + seed); B = []; seen = set()
    for i in rng.permutation(len(A)):                    # cues must identify the melody
        c = tuple(A[i][:CUE])
        if c not in seen: seen.add(c); B.append(A[i])
        if len(B) == K * Z: break
    T = [B[i * Z:(i + 1) * Z] for i in range(K)]
    def evaluate(name, t, f):
        for j in range(t + 1):
            y = f(T[j]); x = np.array(T[j]); ok = (y == x)[:, CUE:]
            rows.append(dict(seed=seed, method=name, after=t, task=j, sym=ok.mean(), exact=ok.all(1).mean()))
    h = SuffixPredictor(M, 48); hs = SuffixPredictor(M + 1, 64);         # hs: symbol M marks the start
    g = NGramLM(M, 8); el = {}
    for t in range(K):
        for n, f in (("HPVC", lambda: [hs.store([M] + list(s)) for s in T[t]]), ("HPVC, no start symbol", lambda: [h.store(s) for s in T[t]]), ("8-gram", lambda: [g.store(s) for s in T[t]])):
            q = time.time(); f(); el[n] = el.get(n, 0) + time.time() - q
        evaluate("HPVC", t, lambda S: gen(lambda y: hs.predict([M] + y), S)); evaluate("HPVC, no start symbol", t, lambda S: gen(h.predict, S)); evaluate("8-gram", t, lambda S: gen(g.predict, S))
    print(seed, el, flush=True)
    for n, C in NETS.items():
        for rep in (False, True) if n == "LSTM" else (False,):
            torch.manual_seed(seed); net = C(M); q = 0; name = n + (" + full replay" if rep else "")
            for t in range(K):
                w = time.time(); fit_lm(net, sum(T[:t + 1], []) if rep else T[t], 250, batch=Z if rep else None, rng=rng); q += time.time() - w
                evaluate(name, t, lambda S: free_run(net, S, CUE))
            el[name] = q; print(seed, name, round(q), [round(r["sym"], 2) for r in rows][-5:], flush=True)
    tm.append(el)
save("e11", dict(rows=rows, time=tm)); import pandas as pd; q = pd.DataFrame(rows); print(q[q.after == K - 1].pivot_table(index="method", columns="task", values="sym").round(3).to_string())
