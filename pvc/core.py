"""Place-value column codes: flat encoding/decoding, precision law, noise horizon, hierarchy."""
import math
import numpy as np


# ---------- flat column (one real weight per symbol) ----------
def encode_flat(s, M, beta=2.0, dtype=np.float64):
    """w_i = sum_k beta^-k [s_k = i], accumulated on line in `dtype`. s: (B, L) ints -> (B, M)."""
    s = np.atleast_2d(s)
    B, L = s.shape
    W = np.zeros((B, M), dtype)
    rows = np.arange(B)
    with np.errstate(under="ignore"):
        for k in range(L):
            W[rows, s[:, k]] += dtype(float(beta) ** -(k + 1))
    return W


def decode_strict_binary(W, L):
    """Digit read-out for beta=2. Emits -1 unless exactly one column is active."""
    W = W.copy()
    B, _ = W.shape
    out = np.full((B, L), -1)
    two, one = W.dtype.type(2), W.dtype.type(1)
    for k in range(L):
        W = W * two
        act = W >= one
        ok = act.sum(1) == 1
        out[ok, k] = act[ok].argmax(1)
        W = W - act.astype(W.dtype)
    return out


def decode_wta(W, L, beta):
    """Winner-take-all read-out: emit argmax, subtract its digit, amplify by beta."""
    W = W.astype(np.float64).copy()
    rows = np.arange(W.shape[0])
    out = np.empty((W.shape[0], L), int)
    for k in range(L):
        j = W.argmax(1)
        out[:, k] = j
        with np.errstate(over="ignore", invalid="ignore"):  # diverges only after a decoding error
            W *= beta
            W[rows, j] -= 1.0
    return out


def p_exact(L, p, M):
    """Exact-recall probability of an i.i.d. uniform sequence, p-bit significand, L <= 2p.
    The last term counts constant sequences: their weight rounds up to 1, which reads out as all ones."""
    if L <= p:
        return 1.0
    r = L - p
    assert r <= p
    # state: number of distinct symbols among the first j positions
    f = np.zeros(M + 1)
    f[0] = 1.0
    for _ in range(r):
        g = np.zeros(M + 1)
        for d in range(M + 1):
            if f[d]:
                g[d] += f[d] * d / M
                if d < M:
                    g[d + 1] += f[d] * (M - d) / M
        f = g * (1 - np.arange(M + 1) / M)
    return f.sum() + float(M) ** (1 - L)


def margin(beta):
    return (beta - 2) / (2 * beta * (beta - 1))


def horizon(eps, beta):
    """Guaranteed number of correctly recalled symbols when every weight error is < eps."""
    if beta <= 2:
        return 0
    x = margin(beta) / eps
    return 0 if x <= 1 else int(math.ceil(math.log(x) / math.log(beta) - 1e-12))


# ---------- hierarchy ----------
def _pad(x, m, fill=-1):
    n = -(-len(x) // m)
    y = np.full(n * m, fill, dtype=np.int64)
    y[: len(x)] = x
    return y.reshape(n, m)


class Level:
    """Units of one level. child[u, c] = address of the c-th distinct child, W[u, c] = its weight."""

    def __init__(self, chunks, beta):
        n, m = chunks.shape
        self.len = (chunks >= 0).sum(1)
        self.child = np.full((n, m), -1, dtype=np.int64)
        self.W = np.zeros((n, m))
        self.nch = np.zeros(n, int)
        rows = np.arange(n)
        for k in range(m):
            x = chunks[:, k]
            v = x >= 0
            hit = self.child == x[:, None]
            slot = np.where(hit.any(1), hit.argmax(1), self.nch)
            slot = np.minimum(slot, m - 1)
            new = v & ~hit.any(1)
            self.child[rows[new], slot[new]] = x[new]
            self.nch[new] += 1
            self.W[rows[v], slot[v]] += float(beta) ** -(k + 1)
        self.m, self.beta = m, beta

    def decode(self, units, W=None):
        W = (self.W if W is None else W)[units].copy()
        ch = self.child[units]
        W[ch < 0] = -np.inf
        rows = np.arange(len(units))
        out = np.full((len(units), self.m), -1, dtype=np.int64)
        for k in range(self.m):
            j = W.argmax(1)
            v = k < self.len[units]
            out[v, k] = ch[rows, j][v]
            W *= self.beta
            W[rows, j] -= 1.0
        return out[out >= 0]


class HPVC:
    """Hierarchical memory of one (long) sequence or of a concatenated corpus."""

    def __init__(self, m=16, beta=2.0, share=True):
        self.m, self.beta, self.share = m, beta, share

    def store(self, s):
        x, self.levels = np.asarray(s, dtype=np.int64), []
        while True:
            c = _pad(x, self.m)
            if self.share:
                c, x = np.unique(c, axis=0, return_inverse=True)
                x = x.ravel()
            else:
                x = np.arange(len(c))
            self.levels.append(Level(c, self.beta))
            if len(x) == 1:
                self.root = x
                return self

    def recall(self, noise=None):
        x = self.root
        for i in range(len(self.levels) - 1, -1, -1):
            x = self.levels[i].decode(x, None if noise is None else noise[i])
        return x

    def noisy(self, sigma, rng):
        return [l.W + rng.normal(0, sigma, l.W.shape) for l in self.levels]

    def quantised(self, bits):
        """Mid-tread uniform quantiser on [0, 1] with 2^bits steps (analogue levels)."""
        q = 2.0 ** bits
        return [np.round(l.W * q) / q for l in self.levels]

    def n_weights(self):
        return int(sum(l.nch.sum() for l in self.levels))

    def bits(self, M):
        """Storage: every synapse keeps an m-digit weight and the address of its child."""
        tot, alph = 0, M
        for l in self.levels:
            a = max(1, math.ceil(math.log2(max(2, alph))))
            tot += int(l.nch.sum()) * (self.m + a)
            alph = len(l.child)
        return tot
