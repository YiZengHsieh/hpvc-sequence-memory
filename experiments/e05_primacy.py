"""E5: how one error changes the similarity to the true sequence, by error position."""
from common import *
from pvc.similarity import *
rng = np.random.default_rng(5); L, M, N = 32, 8, 3000
res = {}
for kind in ("sub", "del", "ins"):
    a = np.zeros((3, L, 0)).tolist()
    for _ in range(N // 10):
        s = rng.integers(0, M, L); W, ln = library([s], M); Q = masks(W)
        for k in range(L):
            q = {"sub": lambda: np.r_[s[:k], (s[k] + rng.integers(1, M)) % M, s[k + 1:]],
                 "del": lambda: np.delete(s, k), "ins": lambda: np.insert(s, k, rng.integers(M))}[kind]()
            a[0][k].append(place_value_all(Q, q, ln)[0]); a[1][k].append(aligned_all(Q, q, ln)[0] / L); a[2][k].append(elastic(Q, q, ln)[0])
    res[kind] = dict(mean=np.mean(a, 2), sd=np.std(a, 2))
# decision inversions: stored A keeps only the first symbol of the cue, stored B misses only the first
inv = {}
for L in (4, 8, 16, 32, 64):
    w = np.zeros(3); n = 2000
    for _ in range(n):
        q = rng.integers(0, M, L); A = (q + rng.integers(1, M, L)) % M; A[0] = q[0]; Bq = q.copy(); Bq[0] = (q[0] + rng.integers(1, M)) % M
        W, ln = library([A, Bq], M); Q = masks(W)
        for i, f in enumerate((lambda: place_value_all(Q, q, ln), lambda: aligned_all(Q, q, ln), lambda: elastic(Q, q, ln))):
            v = f(); w[i] += v[0] >= v[1]
    inv[L] = w / n
save("e05", dict(res=res, inv=inv, L=32, M=M))
print({k: (np.round(v["mean"][:, [0, 1, 4, 31]], 3).tolist()) for k, v in res.items()}, inv)
