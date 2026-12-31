"""Reference methods that need no gradient training."""
import numpy as np
from numba import njit, prange


@njit(cache=True)
def lcs_dp(a, b):
    p = np.zeros(len(b) + 1, np.int64)
    for i in range(len(a)):
        d = 0
        for j in range(len(b)):
            t = p[j + 1]
            p[j + 1] = d + 1 if a[i] == b[j] else max(p[j + 1], p[j])
            d = t
    return p[-1]


@njit(cache=True)
def lev(a, b, fit):
    """Levenshtein distance; fit=True: best placement of a inside b (free ends in b)."""
    p = np.zeros(len(b) + 1, np.int64) if fit else np.arange(len(b) + 1)
    for i in range(len(a)):
        d = p[0]
        p[0] = i + 1
        for j in range(len(b)):
            t = p[j + 1]
            p[j + 1] = min(d + (a[i] != b[j]), t + 1, p[j] + 1)
            d = t
    return p.min() if fit else p[-1]


@njit(cache=True, parallel=True)
def lev_all(q, S, L, fit=False):
    out = np.zeros(len(L), np.int64)
    for n in prange(len(L)):
        out[n] = lev(q, S[n, : L[n]], fit)
    return out


@njit(cache=True)
def dtw(D):
    n, m = D.shape
    C = np.full((n + 1, m + 1), np.inf)
    C[0, 0] = 0
    for i in range(n):
        for j in range(m):
            C[i + 1, j + 1] = D[i, j] + min(C[i, j], C[i, j + 1], C[i + 1, j])
    return C[n, m]


@njit(cache=True, parallel=True)
def dtw_sym_all(q, S, L):
    out = np.zeros(len(L))
    for n in prange(len(L)):
        s = S[n, : L[n]]
        D = np.zeros((len(q), len(s)))
        for i in range(len(q)):
            for j in range(len(s)):
                D[i, j] = q[i] != s[j]
        out[n] = dtw(D)
    return out


class NGramCosine:
    def __init__(self, seqs, M, n=3):
        self.n, self.M = n, M
        self.X = np.stack([self.f(s) for s in seqs])

    def f(self, s):
        s = np.asarray(s)
        code = np.zeros(len(s) - self.n + 1, dtype=np.int64)
        for i in range(self.n):
            code = code * self.M + s[i: len(s) - self.n + 1 + i]
        h = np.bincount((code * 2654435761 % 4294967296) % 8192, minlength=8192).astype(np.float32)
        return h / (np.linalg.norm(h) + 1e-9)

    def score(self, q):
        return self.X @ self.f(q)


class HDC:
    """Hyperdimensional sequence code: bundle of position-permuted random bipolar item vectors."""

    def __init__(self, seqs, M, D=8192, seed=0):
        self.I = np.random.default_rng(seed).choice([-1.0, 1.0], (M, D)).astype(np.float32)
        self.X = np.stack([self.f(s) for s in seqs])

    def f(self, s):
        h = np.zeros(self.I.shape[1], np.float32)
        for k, c in enumerate(s):
            h += np.roll(self.I[c], k)
        return h / np.linalg.norm(h)

    def score(self, q):
        return self.X @ self.f(q)


class ModernHopfield:
    """One softmax update over one-hot sequence patterns, then the nearest stored pattern."""

    def __init__(self, seqs, M, b=8.0):
        self.M, self.T, self.b = M, max(map(len, seqs)), b
        self.X = np.stack([self.f(s) for s in seqs])

    def f(self, s):
        x = np.zeros((self.T, self.M), np.float32)
        s = np.asarray(s)[: self.T]
        x[np.arange(len(s)), s] = 1
        return x.ravel() / np.sqrt(len(s))

    def score(self, q):
        a = self.b * (self.X @ self.f(q))
        a = np.exp(a - a.max())
        return self.X @ ((a / a.sum()) @ self.X)


class NGramLM:
    """Back-off n-gram predictor (longest seen context of order <= K)."""

    def __init__(self, M, K=5):
        self.M, self.K, self.t = M, K, {}

    def store(self, s):
        s = tuple(int(c) for c in s)
        for i in range(len(s)):
            for k in range(min(i, self.K) + 1):
                d = self.t.setdefault(s[i - k: i], np.zeros(self.M))
                d[s[i]] += 1

    def predict(self, ctx):
        ctx = tuple(int(c) for c in ctx)
        for k in range(min(len(ctx), self.K), -1, -1):
            d = self.t.get(ctx[len(ctx) - k:])
            if d is not None:
                return d


@njit(cache=True)
def _htm_overlap(act, pre, perm, conn):
    """Active connected and active potential synapses of every distal segment."""
    c, t = np.zeros(len(pre), np.int64), np.zeros(len(pre), np.int64)
    for g in range(len(pre)):
        for k in range(pre.shape[1]):
            if perm[g, k] >= 0 and act[pre[g, k]]:
                t[g] += 1
                c[g] += perm[g, k] >= conn
    return c, t


class HTM:
    """Compact temporal memory of hierarchical temporal memory (Hawkins and Ahmad, 2016):
    fixed random sparse column code per symbol, bursting, winner cells, distal segments with
    scalar permanences, reinforcement, growth and punishment of false predictions."""

    def __init__(self, M, ncol=512, w=16, cells=32, seg_cap=60000, nsyn=24, th=12, seed=0,
                 inc=0.15, dec=0.05, pun=0.004, init=0.5, conn=0.3):
        r = np.random.default_rng(seed)
        self.code = np.stack([np.sort(r.choice(ncol, w, False)) for _ in range(M)])
        self.M, self.ncol, self.w, self.cells = M, ncol, w, cells
        self.pre = np.zeros((seg_cap, nsyn), np.int64)
        self.perm = np.full((seg_cap, nsyn), -1.0)
        self.owner = np.zeros(seg_cap, np.int64)
        self.freq = np.zeros(M)
        self.bycol = [[] for _ in range(ncol)]   # segments of each column
        self.nseg, self.th, self.nsyn, self.r = 0, th, nsyn, r
        self.inc, self.dec, self.pun, self.init, self.conn = inc, dec, pun, init, conn
        self.reset()

    def reset(self):
        n = self.ncol * self.cells
        self.act = np.zeros(n, bool)
        self.win = np.zeros(0, int)
        self.pred = np.zeros(n, bool)
        self.sa = np.zeros(0, int)
        self.pot = np.zeros(self.nseg, int)

    def step(self, c, learn):
        cols, C = self.code[c], self.cells
        cellm = cols[:, None] * C + np.arange(C)
        p = self.pred[cellm]
        prev, prevwin = self.act, self.win
        act, win = np.zeros_like(prev), []
        own = self.owner[: self.nseg]
        for i in range(self.w):
            if p[i].any():
                z = cellm[i][p[i]]
                act[z] = True
                win.extend(z)
                if learn:
                    for g in self.sa[np.isin(own[self.sa], z)]:
                        self._adapt(g, prev, prevwin)
            else:
                act[cellm[i]] = True
                h = g = np.array(self.bycol[cols[i]], dtype=np.int64)
                h = h[h < len(own)]
                g = g[self.pot[g] >= 6] if len(g) and len(self.pot) == self.nseg else g[:0]
                if len(g):
                    g = g[self.pot[g].argmax()]
                    z = self.owner[g]
                    if learn:
                        self._adapt(g, prev, prevwin)
                else:
                    cnt = np.bincount(own[h] % C, minlength=C)
                    z = cols[i] * C + self.r.choice(np.where(cnt == cnt.min())[0])
                    if learn and len(prevwin) and self.nseg < len(self.pre):
                        k = min(self.nsyn, len(prevwin))
                        self.pre[self.nseg, :k] = self.r.choice(prevwin, k, False)
                        self.perm[self.nseg, :k] = self.init
                        self.owner[self.nseg] = z
                        self.bycol[cols[i]].append(self.nseg)
                        self.nseg += 1
                win.append(z)
        if learn and len(self.sa):
            bad = self.sa[~np.isin(own[self.sa] // C, cols)]
            for g in bad:
                on = prev[self.pre[g]] & (self.perm[g] >= 0)
                self.perm[g][on] = np.maximum(self.perm[g][on] - self.pun, 0)
        self.act, self.win = act, np.array(win)
        pre, perm = self.pre[: self.nseg], self.perm[: self.nseg]
        con, self.pot = _htm_overlap(act, pre, perm, self.conn)
        self.sa = np.where(con >= self.th)[0]
        self.pred = np.zeros_like(act)
        self.pred[self.owner[self.sa]] = True
        if learn:
            self.freq[c] += 1
        # every predicted cell votes for its symbol; symbol frequency breaks ties and serves as fallback
        return self.pred.reshape(self.ncol, C).sum(1)[self.code].sum(1) + 1e-6 * self.freq / max(1, self.freq.sum())

    def _adapt(self, g, prev, prevwin):
        e = self.perm[g] >= 0
        on = prev[self.pre[g]] & e
        self.perm[g][on] = np.minimum(self.perm[g][on] + self.inc, 1)
        off = e & ~on
        self.perm[g][off] = np.maximum(self.perm[g][off] - self.dec, 0)

    def fit(self, seqs, passes):
        for _ in range(passes):
            for s in seqs:
                self.reset()
                for c in s:
                    self.step(c, True)

    def predict(self, ctx):
        self.reset()
        for c in ctx:
            v = self.step(c, False)
        return v
