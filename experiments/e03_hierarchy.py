"""E3: length scaling of flat and hierarchical memories under noise and finite weight levels."""
from common import *
from pvc.core import *
from pvc.data import text
T, M = text()
Ls = [16, 32, 64, 128, 256, 1024, 4096, 16384, 65536, 262144]
rows, R = [], 5
def score(r, s):
    n = min(len(r), len(s)); return (np.asarray(r[:n]) == s[:n]).sum() / len(s)
for L in Ls:
    for rep in range(R):
        rng = np.random.default_rng(1000 * rep + L)
        o = rng.integers(0, len(T) - L); s = T[o:o + L]
        if L <= 1024:
            r = decode_wta(encode_flat(s[None], M), L, 2)[0]
            rows.append(dict(kind="len", model="flat", m=0, L=L, rep=rep, acc=score(r, s), exact=(r == s).all()))
        for m in (8, 16, 32):
            r = HPVC(m).store(s).recall()
            rows.append(dict(kind="len", model="hpvc", m=m, L=L, rep=rep, acc=score(r, s), exact=len(r) == L and (r == s).all()))
# Gaussian weight noise; the guarantee is P(all weight errors < beta^-m / 2)
from scipy.stats import norm
SG = 10.0 ** np.arange(-7, -.99, .25)
for L, RR in ((1024, 40), (16384, 20)):
    for m, b in ((4, 2), (8, 2), (16, 2), (4, 3), (8, 3)):
        for rep in range(RR):
            rng = np.random.default_rng(rep); o = rng.integers(0, len(T) - L); s = T[o:o + L]; h = HPVC(m, b).store(s)
            for sg in SG:
                r = h.recall(h.noisy(sg, rng)); q = 2 * norm.sf(b ** -m / 2 / sg)
                rows.append(dict(kind="noise", m=m, beta=b, L=L, sigma=sg, rep=rep, acc=score(r, s), exact=len(r) == L and (r == s).all(), bound=(1 - q) ** h.n_weights()))
for sg in SG:
    for rep in range(40):
        rng = np.random.default_rng(rep); L = 1024; o = rng.integers(0, len(T) - L); s = T[o:o + L]
        W = encode_flat(s[None], M, 2); r = decode_wta(W + rng.normal(0, sg, W.shape), L, 2)[0]
        rows.append(dict(kind="noise", m=0, beta=2, L=L, sigma=sg, rep=rep, acc=score(r, s), exact=(r == s).all(), bound=0))
# uniform quantisation to 2^b levels
for m in (4, 8, 12, 16):
    for bits in range(2, 19):
        for rep in range(R):
            rng = np.random.default_rng(rep); L = 4096; o = rng.integers(0, len(T) - L); s = T[o:o + L]
            h = HPVC(m, 2).store(s); r = h.recall(h.quantised(bits))
            rows.append(dict(kind="bits", m=m, bits=bits, rep=rep, acc=score(r, s), exact=len(r) == L and (r == s).all()))
save("e03", rows)
import pandas as pd; d = pd.DataFrame(rows); n = d[d.kind == "noise"]; g = n.groupby(["L", "m", "beta", "sigma"])[["exact", "bound"]].mean()
print(g.exact.unstack(3).round(2).to_string()); print("sim - bound, min:", (g.exact - g.bound).min())
