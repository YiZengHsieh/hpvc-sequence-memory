"""E16: can one system keep what it stored AND predict what it never saw? 222 chorales arrive in five blocks."""
from common import *
import torch
from pvc.data import melodies
from pvc.similarity import SuffixPredictor
from pvc.nets import *
d, M = melodies(); V, E = d["valid"], d["test"]; CUE, T0, K = 8, 48, 5; rows = []
class Suffix(SuffixPredictor):
    def longest(self, ctx, K):
        D, best, k, n = None, None, 0, 0
        for c in reversed(ctx[-K:]):
            X = self.mask[c] << k; D = X if D is None else D & X
            if not D: break
            v = self._votes(D)
            if v.sum(): best, n = v, k + 1
            k += 1
        return best, n
def probs(net, S):
    X = pad(S)
    with torch.no_grad(): p = torch.softmax(net(X[:, :-1].clamp(min=0)), -1).numpy()
    return [p[i, :len(s) - 1] for i, s in enumerate(S)]
def gen_acc(P, S): return np.concatenate([p.argmax(1) == s[1:] for p, s in zip(P, S)]).mean()
def recall_net(net, S): return (free_run(net, [s[:T0] for s in S], CUE) == np.array([s[:T0] for s in S]))[:, CUE:].mean()
for seed in range(3):
    rng = np.random.default_rng(1600 + seed); A = [d["train"][i] for i in rng.permutation(len(d["train"]))]
    B = [A[i::K] for i in range(K)]; cnt = {}
    for s in A: cnt[tuple(s[:CUE])] = cnt.get(tuple(s[:CUE]), 0) + 1
    R = [s for s in A if len(s) >= T0 and cnt[tuple(s[:CUE])] == 1]              # cues that identify one melody
    add = lambda m, st, r, g, **k: (rows.append(dict(seed=seed, method=m, steps=st, recall=r, unseen=g, **k)), print(seed, m, st, round(r, 3), round(g, 3), k, flush=True))
    hs = Suffix(M + 1, 64); [hs.store([M] + list(s)) for s in A]
    def hp(S, k): return [np.array([(lambda v: v[:M] / v[:M].sum())(hs.longest(list(s[:i]), k)[0]) if hs.longest(list(s[:i]), k)[0] is not None else np.ones(M) / M for i in range(1, len(s))]) for s in S]
    def rec(f):
        o = []
        for s in R:
            y = list(s[:CUE])
            while len(y) < T0: y.append(int(np.argmax(f(y))))
            o.append(np.array(y) == s[:T0])
        return np.array(o)[:, CUE:].mean()
    rh = rec(lambda y: hs.longest([M] + y, 64)[0][:M]); PV = {k: hp(V, k) for k in (2, 3, 4, 6, 8)}; k = max(PV, key=lambda k: gen_acc(PV[k], V)); PE = hp(E, k)
    add("HPVC", 0, rh, gen_acc(PE, E), ctx=k, cues=len(R))
    # networks: blocks one after another (st steps each), or all data at once
    seq = {}
    for st in (25, 50, 100, 200, 400):
        torch.manual_seed(seed); net = LSTM(M, 128)
        for b in B: fit_lm(net, b, st, 2e-3, batch=32, rng=rng)
        seq[st] = net; add("LSTM, blocks", st, recall_net(net, R), gen_acc(probs(net, E), E), val=gen_acc(probs(net, V), V))
    torch.manual_seed(seed); net = LSTM(M, 128); done = 0
    for st in (50, 100, 200, 400, 800, 1600, 3200):
        fit_lm(net, A, st - done, 2e-3, batch=32, rng=rng); done = st; add("LSTM, all data", st, recall_net(net, R), gen_acc(probs(net, E), E), val=gen_acc(probs(net, V), V))
    # combination: recall when more than CUE symbols (start symbol included) match a stored melody, else mix both predictors
    best = (-1,)
    for st, nt in seq.items():
        Q = probs(nt, V)
        for a in (0, .2, .4, .6, .8, 1):
            g = gen_acc([a * p + (1 - a) * q for p, q in zip(PV[k], Q)], V); best = max(best, (g, st, a))
    _, st, a = best; nt = seq[st]
    def comb(y, q):
        v, n = hs.longest([M] + y, 64)
        if v is not None and n > CUE and v[:M].sum(): return v[:M]
        w = hs.longest(y, k)[0]; w = np.ones(M) / M if w is None or not w[:M].sum() else w[:M] / w[:M].sum(); return a * w + (1 - a) * q
    QE = probs(nt, E); g = np.concatenate([[np.argmax(comb(list(s[:i]), QE[j][i - 1])) == s[i] for i in range(1, len(s))] for j, s in enumerate(E)]).mean()
    def f(y):
        with torch.no_grad(): q = torch.softmax(nt(torch.tensor([y]))[0, -1], -1).numpy()
        return comb(y, q)
    add("HPVC + LSTM", st, rec(f), g, mix=a)
save("e16", rows); import pandas as pd; print(pd.DataFrame(rows).groupby(["method", "steps"])[["recall", "unseen"]].mean().round(3).to_string())
