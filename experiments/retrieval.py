"""Shared retrieval bench: identify the stored sequence that produced a corrupted cue."""
from common import *
import torch, torch.nn.functional as F
from pvc.similarity import *
from pvc.baselines import *
from pvc.data import corrupt, pad_np
from pvc.nets import LSTM, Transformer, Mamba, pad

ORDER = ["PV column (original)", "HPVC aligned", "HPVC elastic", "HPVC adaptive", "Modern Hopfield", "HDC", "3-gram cosine", "DTW", "Edit distance (list)"]

class Bench:
    def __init__(self, seqs, M):
        self.seqs, self.M = seqs, M
        W, self.L = library(seqs, M); self.Q = masks(W); self.S, _ = pad_np(seqs)
        self.ng, self.hd, self.mh = NGramCosine(seqs, M), HDC(seqs, M), ModernHopfield(seqs, M)

    def scores(self, q):
        Q, L = self.Q, self.L
        return {"PV column (original)": place_value_all(Q, q, L), "HPVC aligned": aligned_all(Q, q, L), "HPVC elastic": elastic(Q, q, L), "HPVC adaptive": adaptive(Q, q, L),
                "Modern Hopfield": self.mh.score(q), "HDC": self.hd.score(q), "3-gram cosine": self.ng.score(q),
                "DTW": -dtw_sym_all(q, self.S, L), "Edit distance (list)": -lev_all(q, self.S, L)}

def train_classifier(cls, seqs, M, seed, max_steps=8000, patience=1500, every=250, noise=(.15, .08, .08), **k):
    """Sequence classifier trained with fresh corruptions of every stored sequence (known channel).
    Training stops when the accuracy on held-out corrupted cues has not improved for `patience`
    steps; the best state is kept. Returns the network, the cue length and the learning curve."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed); T = int(max(map(len, seqs)) * 1.3)
    vr = np.random.default_rng(50000 + seed); n = len(seqs)
    V = pad([corrupt(s, M, .1, .05, .05, vr) for s in seqs], M, T); C = pad(seqs, M, T); y = torch.arange(n)
    net = cls(M + 1, out=n, **k); opt = torch.optim.Adam(net.parameters(), 1e-3); best, state, at, curve = -1, None, 0, []
    for t in range(1, max_steps + 1):
        i = rng.integers(0, n, 48); g = rng.random() * 1.5
        X = pad([corrupt(seqs[j], M, *(g * z for z in noise), rng) for j in i], M, T)
        loss = F.cross_entropy(net_pool(net, X, M), torch.as_tensor(i))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        if t % every == 0:
            with torch.no_grad(): a, c = ((net_pool(net, Z, M).argmax(1) == y).float().mean().item() for Z in (V, C))
            curve.append((t, a, c)); print(cls.__name__, seed, t, round(a, 3), round(c, 3), flush=True)
            if a > best: best, at, state = a, t, {q: v.clone() for q, v in net.state_dict().items()}
            if t - at >= patience: break
    net.load_state_dict(state); return net, T, curve

def net_pool(net, X, M):
    m = (X != M).float().unsqueeze(-1); h = net.h(X)
    return net.o((h * m).sum(1) / m.sum(1))

def argmax_unique(v, rng):
    b = np.flatnonzero(np.asarray(v) >= np.max(v) - 1e-12); return rng.choice(b)
