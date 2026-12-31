"""E2: recall horizon of a flat column under bounded weight error, for several expansion bases."""
from common import *
from pvc.core import *
rng = np.random.default_rng(2)
B = [2, 2.25, 2.5, 3, 4, 6, 8]; EPS = 10.0 ** np.arange(-9, -0.9, .5); L, M, N = 40, 8, 4000
rows = []
for b in B:
    s = rng.integers(0, M, (N, L))
    s[: N // 2] = rng.integers(0, 2, (N // 2, L))      # long runs of few symbols: hard cases
    # hardest family: symbol 1 at k, symbol 0 everywhere after it
    for i in range(N // 4):
        k = rng.integers(0, L); s[i, k] = 1; s[i, k + 1:] = 0
    W = encode_flat(s, M, b)
    for e in EPS:
        n = e * rng.choice([-1, 1], W.shape)
        n[: N // 4, 0] = e; n[: N // 4, 1] = -e
        bad = decode_wta(W + n, L, b) != s
        h = np.where(bad.any(1), bad.argmax(1), L)
        rows.append(dict(beta=b, eps=e, theory=min(L, horizon(e, b)), worst=h.min(), mean=h[N // 4:].mean()))
save("e02", dict(rows=rows, L=L, M=M, N=N))
assert all(r["worst"] >= r["theory"] for r in rows)
for b in B: print(b, [(r["theory"], int(r["worst"]), round(r["mean"], 1)) for r in rows if r["beta"] == b][::2])
