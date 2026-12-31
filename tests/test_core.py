import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import itertools
import numpy as np
from pvc.core import *
from pvc.similarity import *
from pvc.baselines import lcs_dp

rng = np.random.default_rng(0)


def test_slide_example():
    s = np.array([[0, 1, 1, 2, 0, 3, 4]])  # a p p l a u d
    assert np.allclose(encode_flat(s, 5)[0], [.53125, .375, .0625, .015625, .0078125])
    W, L = library([s[0]], 5)
    pv = lambda q: place_value_all(masks(W), np.array(q), L)[0]
    assert abs(pv([0]) - 64 / 127) < 1e-12 and abs(pv([1, 1, 2, 0, 3, 4]) - 63 / 127) < 1e-12


def test_span_condition():
    for dt, p in ((np.float16, 11), (np.float32, 24), (np.float64, 53)):
        for L in (p, p + 1, p + 4):
            s = rng.integers(0, 6, (4000, L))
            s[:5] = np.arange(5)[:, None]          # constant sequences
            s[5:200] = rng.integers(0, 2, (195, L))
            ok = (decode_strict_binary(encode_flat(s, 6, dtype=dt), L) == s).all(1)
            span = np.array([max(np.ptp(np.where(r == c)[0]) + 1 for c in set(r)) for r in s])
            assert (ok == ((span <= p) | (s == s[:, :1]).all(1))).all()


def test_p_exact_bruteforce():
    p, M = 3, 3
    for L in (4, 5, 6):
        n = sum(all(L - 1 - r[::-1].index(c) - r.index(c) < p for c in set(r)) or len(set(r)) == 1
                for r in itertools.product(range(M), repeat=L))
        assert abs(n / M ** L - p_exact(L, p, M)) < 1e-12


def test_horizon_guarantee():
    for b in (2.5, 3, 4, 6):
        for eps in (1e-2, 1e-4, 1e-6):
            k = horizon(eps, b)
            for sgn in (rng.uniform(-1, 1, (3000, 5)), rng.choice([-1, 1], (3000, 5))):
                s = rng.integers(0, 5, (3000, 30))
                r = decode_wta(encode_flat(s, 5, b) + .999999 * eps * sgn, 30, b)
                assert (r[:, :k] == s[:, :k]).all()


def test_hierarchy_exact():
    for m in (2, 5, 16):
        for sh in (True, False):
            for L in (1, 7, 100, 3000):
                s = rng.integers(0, 7, L)
                assert (HPVC(m, 2.0, sh).store(s).recall() == s).all()


def test_lcs():
    S = [rng.integers(0, 4, rng.integers(5, 150)) for _ in range(60)]
    W, L = library(S, 4)
    for _ in range(20):
        q = rng.integers(0, 4, rng.integers(5, 150))
        assert (lcs_all(masks(W), q, L) == [lcs_dp(q, s) for s in S]).all()


def test_suffix():
    sp = SuffixPredictor(4)
    sp.store([0, 1, 2, 3]); sp.store([3, 1, 0])
    assert sp.predict([0, 1]).argmax() == 2 and sp.predict([3, 1]).argmax() == 0


def test_binary_unit_margin():
    """beta^-m/2 is sufficient for every beta >= 2 and tight for beta = 2."""
    for m in (2, 4, 7):
        for b in (2, 2.5, 3):
            e = .999999 * b ** -m / 2
            s = rng.integers(0, 3, (3000, m))
            n = e * rng.choice([-1, 1], (3000, 3))
            assert (decode_wta(encode_flat(s, 3, b) + n, m, b) == s).all()
        s = np.array([[1] + [0] * (m - 1)])
        e = 1.0001 * 2.0 ** -m / 2
        assert not (decode_wta(encode_flat(s, 3) + e * np.array([[1, -1, 0]]), m, 2) == s).all()
