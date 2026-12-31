"""E11 (HTM part; same tasks and seeds as e11_continual.py): sequential storage of chorale melodies: five tasks of 16 melodies, recall of all earlier tasks."""
from common import *
import torch
from pvc.data import melodies
from pvc.similarity import SuffixPredictor
from pvc.baselines import HTM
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
    ht = HTM(M, seg_cap=150000, seed=seed); q = 0
    for t in range(K):
        w = time.time(); ht.fit(T[t], 30); q += time.time() - w
        evaluate("HTM", t, lambda S: gen(ht.predict, S)); print(seed, t, round(q), ht.nseg, [round(r["sym"], 3) for r in rows][-t - 1:], flush=True)
    tm.append({"HTM": q}); save("e11_htm", dict(rows=rows, time=tm))
