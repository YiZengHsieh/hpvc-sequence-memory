"""E12: next-note prediction on held-out chorales, against the number of stored melodies."""
from common import *
import torch
from pvc.data import melodies
from pvc.similarity import SuffixPredictor
from pvc.baselines import NGramLM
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
        for name, mk, ks in (("HPVC", lambda k: SuffixPredictor(M, k), (1, 2, 3, 4, 6, 8, 16)), ("n-gram", lambda k: NGramLM(M, k), (1, 2, 3, 4, 5, 6))):
            b = (-1, None, None)
            for k in ks:
                h = mk(k); [h.store(s) for s in S]; a = acc(h.predict, V); b = max(b, (a, k, h), key=lambda z: z[0])
            rows.append(dict(seed=seed, n=n, method=name, acc=acc(b[2].predict, E), hyper=b[1]))
        for name, C in NETS.items():
            torch.manual_seed(seed); net = C(M, d=64); fit_lm(net, S, 250 if name == "Mamba" else 400, 2e-3, batch=min(n, 32), rng=rng, valid=V); rows.append(dict(seed=seed, n=n, method=name, acc=nacc(net)))
        print(seed, n, [(r["method"], round(r["acc"], 3), r.get("hyper")) for r in rows if r["seed"] == seed and r["n"] == n], flush=True)
save("e12", dict(rows=rows, unigram=uni))
