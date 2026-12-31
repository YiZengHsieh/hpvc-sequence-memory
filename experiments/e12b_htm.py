"""E12 (HTM part; same splits and seeds as e12_prediction.py): next-note prediction on held-out chorales, against the number of stored melodies."""
from common import *
import torch
from pvc.data import melodies
from pvc.similarity import SuffixPredictor
from pvc.baselines import HTM
from pvc.nets import *
d, M = melodies(); V, E = d["valid"], d["test"]; rows = []
def acc(pred, S):
    a = [[np.argmax(pred(list(s[:i]))) == s[i] for i in range(1, len(s))] for s in S]; return np.concatenate(a).mean()
def nacc(net):
    X = pad(E)
    with torch.no_grad(): p = net(X[:, :-1].clamp(min=0)).argmax(-1)
    m = X[:, 1:] >= 0; return (p == X[:, 1:])[m].float().mean().item()
u = np.bincount(np.concatenate(d["train"]), minlength=M).argmax(); uni = np.mean(np.concatenate([s[1:] for s in E]) == u)
for seed in range(3):
    rng = np.random.default_rng(1200 + seed); order = rng.permutation(len(d["train"]))
    for n in (10, 30, 100, len(order)):
        S = [d["train"][i] for i in order[:n]]
        ht = HTM(M, seg_cap=80000, seed=seed); ht.fit(S, 5); hit = c = 0
        for s in E:
            ht.reset()
            for i in range(len(s) - 1): hit += ht.step(s[i], False).argmax() == s[i + 1]; c += 1
        rows.append(dict(seed=seed, n=n, method="HTM", acc=hit / c)); print(rows[-1], flush=True); save("e12_htm", rows)
