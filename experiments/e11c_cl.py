"""E11 (continual-learning baselines; same tasks as e11_continual.py): elastic weight consolidation
and a small replay buffer. The penalty weight is chosen on a separate development task order."""
from common import *
import torch
from pvc.data import melodies
from pvc.nets import *
d, M = melodies(); A = [s[:48] for s in sum(d.values(), []) if len(s) >= 48]; K, Z, CUE, BUF = 5, 16, 8, 4
def tasks(s):
    rng = np.random.default_rng(s); B, seen = [], set()
    for i in rng.permutation(len(A)):
        c = tuple(A[i][:CUE])
        if c not in seen: seen.add(c); B.append(A[i])
        if len(B) == K * Z: break
    return [B[i * Z:(i + 1) * Z] for i in range(K)]
def run(C, seed, order, lam=None, buf=0, steps=250):
    """Returns rows of recall after every task and the learning time."""
    T = tasks(order); torch.manual_seed(seed); rng = np.random.default_rng(order); net = C(M); e = EWC(lam) if lam else None; rows, q, mem = [], 0, []
    for t in range(K):
        w = time.time()
        fit_lm(net, T[t] + mem, steps, penalty=e if e and e.mem else None)
        if e and t < K - 1: e.finish_task(net, T[t])
        if buf: mem += [T[t][i] for i in rng.choice(Z, buf, False)]
        q += time.time() - w
        for j in range(t + 1):
            ok = (free_run(net, T[j], CUE) == np.array(T[j]))[:, CUE:]; rows.append(dict(seed=seed, after=t, task=j, sym=ok.mean(), exact=ok.all(1).mean()))
    return rows, q
if __name__ == "__main__":
    dev, best = [], {}
    for n in ("LSTM", "Transformer"):
        for lam in 10.0 ** np.arange(-5, 7):
            r, _ = run(NETS[n], 99, 1199, lam); r = [x for x in r if x["after"] == K - 1]
            dev.append(dict(method=n, lam=lam, all=np.mean([x["sym"] for x in r]), last=r[-1]["sym"])); print(dev[-1], flush=True)
        best[n] = max((x for x in dev if x["method"] == n), key=lambda x: x["all"])["lam"]
    rows, tm = [], []
    for seed in range(3):
        for n in ("LSTM", "Transformer"):
            for name, k in ((n + " + EWC", dict(lam=best[n])), (n + " + small replay", dict(buf=BUF))):
                r, q = run(NETS[n], seed, 1100 + seed, **k); rows += [dict(x, method=name) for x in r]; tm.append(dict(method=name, s=q))
                print(seed, name, [round(x["sym"], 2) for x in r][-5:], round(q), flush=True)
    save("e11_cl", dict(rows=rows, time=tm, dev=dev, best=best))
