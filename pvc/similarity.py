"""Similarity read-outs that act directly on column weights (as binary match masks)."""
import numpy as np
from numba import njit, prange

BITS = 32  # digits per unit: every weight is exact in float64


def library(seqs, M):
    """Column weights of a library of sequences.
    Returns W (N, M, U) float64 place-value weights with beta=2, and the lengths."""
    N, Lm = len(seqs), max(map(len, seqs))
    U = -(-Lm // BITS)
    W = np.zeros((N, M, U))
    for n, s in enumerate(seqs):
        for k, c in enumerate(s):
            W[n, c, k // BITS] += 2.0 ** -(k % BITS + 1)
    return W, np.array([len(s) for s in seqs])


def masks(W):
    """Weights -> integer masks, first symbol in the least significant bit (exact)."""
    x = np.round(W * 2.0 ** BITS).astype(np.uint64)
    y = np.zeros_like(x)
    for b in range(BITS):
        y |= ((x >> np.uint64(BITS - 1 - b)) & np.uint64(1)) << np.uint64(b)
    return y


@njit(cache=True)
def _pop(v):
    c = 0
    while v:
        v &= v - np.uint64(1)
        c += 1
    return c


@njit(cache=True, parallel=True)
def lcs_all(Q, q, L):
    """LCS length of cue q with every stored sequence; one add/and/or per unit and cue symbol."""
    N, M, U = Q.shape
    full = np.uint64(0xFFFFFFFF)
    out = np.zeros(N, np.int64)
    for n in prange(N):
        V = np.full(U, full)
        nu = (L[n] + 31) // 32
        for t in range(len(q)):
            c = np.uint64(0)
            for u in range(nu):
                y = V[u] & Q[n, q[t], u]
                s = V[u] + y + c
                c = s >> np.uint64(32)
                V[u] = (s & full) | (V[u] & ~y & full)
        z = 0
        for u in range(nu):
            v = ~V[u] & full
            top = L[n] - 32 * u
            if top < 32:
                v &= (np.uint64(1) << np.uint64(top)) - np.uint64(1)
            z += _pop(v)
        out[n] = z
    return out


@njit(cache=True, parallel=True)
def aligned_all(Q, q, L):
    """Number of positions where cue and stored sequence agree (uniform digit weights)."""
    N = Q.shape[0]
    out = np.zeros(N, np.int64)
    for n in prange(N):
        z = 0
        for t in range(min(len(q), L[n])):
            z += int((Q[n, q[t], t // 32] >> np.uint64(t % 32)) & np.uint64(1))
        out[n] = z
    return out


@njit(cache=True, parallel=True)
def place_value_all(Q, q, L):
    """Read-out of the original neural-column model: a matched symbol at stored position k adds
    2^-k; stored symbols are skipped until the cue symbol is found; absent cue symbols are dropped."""
    N = Q.shape[0]
    out = np.zeros(N)
    for n in prange(N):
        pos, z = 0, 0.0
        for t in range(len(q)):
            k = int(L[n])
            u = pos // 32
            if pos < L[n]:
                v = (Q[n, q[t], u] >> np.uint64(pos % 32)) << np.uint64(pos % 32)
                while not v and u + 1 < Q.shape[2]:   # skip whole words without the cue symbol
                    u += 1
                    v = Q[n, q[t], u]
                if v:
                    k = 32 * u
                    while not v & np.uint64(1):
                        v >>= np.uint64(1)
                        k += 1
            if k < L[n]:
                z += 2.0 ** -(k + 1)
                pos = k + 1
        out[n] = z / (1 - 2.0 ** -float(L[n]))
    return out


@njit(cache=True, parallel=True)
def vote_all(Q, q, L, band):
    """Offset voting for fragment cues: best number of agreements over offsets, summed over a
    band of neighbouring offsets so that a few insertions/deletions are tolerated."""
    N = Q.shape[0]
    T = len(q)
    out = np.zeros(N, np.int64)
    for n in prange(N):
        cnt = np.zeros(L[n] + T, np.int64)
        for t in range(T):
            for u in range((L[n] + 31) // 32):
                v = Q[n, q[t], u]
                base = 32 * u - t + T
                b = 0
                while v:
                    if v & np.uint64(1):
                        cnt[base + b] += 1
                    v >>= np.uint64(1)
                    b += 1
        s, best = 0, 0
        w = 2 * band + 1
        for o in range(len(cnt)):
            s += cnt[o]
            if o >= w:
                s -= cnt[o - w]
            best = max(best, s)
        out[n] = best
    return out


def elastic(Q, q, L):
    """Elastic similarity 2 LCS / (|q| + L)."""
    return 2 * lcs_all(Q, q, L) / (len(q) + L)


def confidence(v):
    """Lead of the best score over the runner-up, in standard deviations of the other scores."""
    o = np.partition(np.asarray(v, float), -2)
    return (o[-1] - o[-2]) / (o[:-1].std() + 1e-9)


def adaptive(Q, q, L):
    """Label-free choice between the two read-outs: the one whose winner stands out more."""
    a, e = 2 * aligned_all(Q, q, L) / (len(q) + L), elastic(Q, q, L)
    return a if confidence(a) > confidence(e) else e


class SuffixPredictor:
    """Next-symbol prediction: AND of shifted match masks finds the stored positions that share
    the longest suffix with the context; their successors vote."""

    def __init__(self, M, max_ctx=16):
        self.M, self.K = M, max_ctx
        self.mask = [0] * M
        self.n = 0
        self.seq = []

    def store(self, s):
        for c in list(s) + [-1]:  # -1: boundary, never matched
            if c >= 0:
                self.mask[c] |= 1 << self.n
            self.seq.append(c)
            self.n += 1

    def predict(self, ctx):
        D, best, k = None, None, 0
        for c in reversed(ctx[-self.K:]):
            X = self.mask[c] << k if k else self.mask[c]
            D = X if D is None else D & X
            if not D:
                break
            v = self._votes(D)
            if v.sum():
                best = v
            k += 1
        return best if best is not None else np.bincount(
            [c for c in self.seq if c >= 0], minlength=self.M)

    def _votes(self, D):
        v = np.zeros(self.M)
        for c in range(self.M):
            v[c] = ((D << 1) & self.mask[c]).bit_count()
        return v
