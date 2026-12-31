"""E1: exact recall of flat columns against word length, theory and real floating-point types."""
from common import *
import torch
from pvc.core import *
rng = np.random.default_rng(1)
P = {"bfloat16": 8, "float16": 11, "float32": 24, "float64": 53}
N = 20000

def bf16(s, M):
    W = torch.zeros((len(s), M), dtype=torch.bfloat16); r = torch.arange(len(s))
    for k in range(s.shape[1]):
        W[r, torch.as_tensor(s[:, k])] += torch.tensor(2.0 ** -(k + 1), dtype=torch.bfloat16)
    return W.double().numpy()   # decoding of an already rounded weight is exact in float64

out = {"N": N, "curves": []}
for name, p in P.items():
    for M in (2, 4, 8, 26, 64):
        for L in range(max(1, p - 3), min(2 * p, p + 12) + 1):
            s = rng.integers(0, M, (N, L))
            W = bf16(s, M) if name == "bfloat16" else encode_flat(s, M, dtype=getattr(np, name))
            acc = (decode_strict_binary(W, L) == s).all(1).mean()
            out["curves"].append(dict(type=name, p=p, M=M, L=L, sim=acc, theory=p_exact(L, p, M)))
save("e01", out)
d = [abs(c["sim"] - c["theory"]) for c in out["curves"]]; print("max dev", max(d), "mean", np.mean(d), len(d))
