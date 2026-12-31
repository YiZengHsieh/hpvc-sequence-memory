"""E17: growth with the stored stream. (a) time of one elastic query, (b) next-character accuracy on unseen text."""
from common import *
from pvc.similarity import library, masks, lcs_all, SuffixPredictor
from pvc.data import text, corrupt
rng = np.random.default_rng(17); M, Ln = 16, 64; t = []
for N in (156, 1562, 15625, 156250, 468750):
    S = rng.integers(0, M, (N, Ln)); Q = np.zeros((N, M, 2), np.uint64)            # masks written directly, equal to masks(library(S, M)[0])
    for k in range(Ln): np.bitwise_or.at(Q, (np.arange(N), S[:, k], k // 32), np.uint64(1 << (k % 32)))
    if N == 156: assert (Q == masks(library(S, M)[0])).all()
    L = np.full(N, Ln); ok, el = [], []
    for r in range(11 if N < 1e5 else 6):
        j = rng.integers(N); q = corrupt(S[j], M, .1, .1, .1, rng); a = time.perf_counter(); v = 2 * lcs_all(Q, q, L) / (len(q) + L); el.append(time.perf_counter() - a); ok.append(v.argmax() == j)
    t.append(dict(symbols=N * Ln, s=np.median(el[1:]), hit=np.mean(ok))); print(t[-1], flush=True); del Q, S
x, y = np.log10([r["symbols"] for r in t]), np.log10([r["s"] for r in t]); slope = np.polyfit(x[1:], y[1:], 1)[0]
X, MT = text(); te = X[-60000:]; va = X[-111539:-60000]; rows = []; full = X[:1000000]
pos = {s: (np.random.default_rng(170 + s).integers(100, 50000, 1500), np.random.default_rng(180 + s).integers(100, 50000, 400)) for s in range(3)}
for n in (1000, 10000, 100000, 1000000):
    for s in range(3):
        o = np.random.default_rng(190 + s).integers(0, len(full) - n + 1); tr = full[o:o + n]; h = SuffixPredictor(MT, 12); h.mask = [0] * MT
        for c in range(MT): h.mask[c] = int.from_bytes(np.packbits(tr == c, bitorder="little").tobytes(), "little")
        h.n, h.seq = n, tr; un = np.bincount(tr, minlength=MT)
        def run(Z, P, k):
            h.K = k; hit = 0
            for p in P: hit += np.argmax(h.predict(list(Z[p - 16:p]))) == Z[p]
            return hit / len(P)
        k = max((3, 4, 5, 6, 8), key=lambda k: run(va, pos[s][1], k)); rows.append(dict(n=n, seed=s, ctx=k, acc=run(te, pos[s][0], k))); print(rows[-1], flush=True)
        if n == 1000000 and s == 2: break
save("e17", dict(time=t, slope=slope, pred=rows)); print("slope", slope)
