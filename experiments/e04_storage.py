"""E4: storage in bits per symbol on text, DNA and melodies."""
from common import *
import lzma, zlib, math
from pvc.core import *
from pvc.data import text, dna, melodies
rng = np.random.default_rng(4)
T, MT = text(); G, MG = dna(); d, MD = melodies(); S = np.concatenate(sum(d.values(), []))
sets = {"Text": (T[:131072], MT), "DNA": (G[:131072], MG), "Melody": (S, MD), "Random": (rng.integers(0, 16, 131072), 16)}
rows, sm = [], {}
for n, (s, M) in sets.items():
    p = np.bincount(s, minlength=M) / len(s); p = p[p > 0]; b = s.astype(np.uint8).tobytes()
    sm[n] = dict(L=len(s), M=M, raw=math.ceil(math.log2(M)), H0=-(p * np.log2(p)).sum(), flat=M,
                 zlib=8 * len(zlib.compress(b, 9)) / len(s), lzma=8 * len(lzma.compress(b)) / len(s))
    for m in (2, 3, 4, 6, 8, 12, 16, 24, 32):
        for sh in (True, False):
            h = HPVC(m, 2, sh).store(s); assert (h.recall() == s).all()
            rows.append(dict(set=n, m=m, share=sh, bps=h.bits(M) / len(s), weights=h.n_weights() / len(s), depth=len(h.levels)))
# growth of bits/symbol with length on text
grow = []
for L in (1024, 4096, 16384, 65536, 262144, 1048576):
    for m in (2, 4, 8): grow.append(dict(L=L, m=m, bps=HPVC(m).store(T[:L]).bits(MT) / L))
save("e04", dict(rows=rows, summary=sm, grow=grow))
import pandas as pd; q = pd.DataFrame(rows); print(q.pivot_table(index=["set", "share"], columns="m", values="bps").round(2).to_string()); print(pd.DataFrame(sm).round(2).to_string()); print(pd.DataFrame(grow).pivot(index="L", columns="m", values="bps"))
