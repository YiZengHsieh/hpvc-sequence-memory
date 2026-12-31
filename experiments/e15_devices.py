"""E15: how far better weights carry a flat column. Real melodies in d-digit weights, and the capacity bound of Theorem 4."""
from common import *
import math
from pvc.core import encode_flat, decode_strict_binary, HPVC
from pvc.data import melodies
d, M = melodies(); S = sum(d.values(), []); L = np.array([len(s) for s in S]); rows = []
def level(W, b): q = 2.0 ** b; return np.round(W * q) / q                       # uniform levels, step 2^-b
for b in range(1, 53):
    k = []
    for s in S:
        if len(s) > 52: k.append(False); continue                               # more digits than float64 holds: checked below
        k.append((decode_strict_binary(level(encode_flat(s, M), b), len(s))[0] == s).all())
    rows.append(dict(b=b, exact=np.mean(k)))
# exact integers for all lengths: digits beyond b are rounded away, so recall needs b >= L (up to rounding of the last digit)
def exact_int(s, b):
    n = len(s); w = [0] * M
    for k, c in enumerate(s): w[c] += 1 << (n - 1 - k)
    if b < n:
        r = 1 << (n - b); w = [((x + r // 2) // r) * r for x in w]               # ties upwards
    for k, c in enumerate(s):
        a = [i for i in range(M) if (w[i] >> (n - 1 - k)) & 1 or w[i] >> n]
        if a != [c]: return False
    return True
big = [dict(b=b, exact=np.mean([exact_int(s, b) for s in S])) for b in range(1, 161)]
h4 = np.mean([(HPVC(4).store(s).recall(HPVC(4).store(s).quantised(4)) == s).all() for s in S])
need = L.sum() * math.log2(M)                                                   # bits for arbitrary sequences of this total length
out = dict(big=big, float=rows, M=M, n=len(S), Lmin=int(L.min()), Lmed=float(np.median(L)), Lmax=int(L.max()), total=int(L.sum()), hpvc4=h4, need_bits=need, digits_fixed=need / M)
save("e15", out); e = {r["b"]: r["exact"] for r in big}; print({k: v for k, v in out.items() if k not in ("big", "float")}); print({b: round(e[b], 3) for b in (4, 11, 21, 31, 40, 53, 60, 80, 100, 160)})
print("float vs integer, max difference for b<=52:", max(abs(r["exact"] - e[r["b"]]) for r in rows))
