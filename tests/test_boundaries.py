"""Boundary cases of Theorems 1, 2(a) and 5 in exact rational arithmetic, over all short sequences."""
import itertools, math
from fractions import Fraction as F
import pytest


def rnd(x, p):
    """Round to a p-bit significand, nearest, ties to even."""
    e = math.floor(math.log2(x))
    while F(2) ** e > x: e -= 1
    while F(2) ** (e + 1) <= x: e += 1
    u = F(2) ** (e - p + 1)
    return round(x / u) * u          # Fraction.__round__ rounds ties to even


def strict(w, L):
    out = []
    for _ in range(L):
        w = [2 * x for x in w]
        a = [i for i, x in enumerate(w) if x >= 1]
        w = [x - 1 if x >= 1 else x for x in w]
        out.append(a[0] if len(a) == 1 else -1)
    return out


@pytest.mark.parametrize("p", [1, 2, 3, 4, 5])
def test_span_condition(p):
    for M, Lm in ((2, 11), (3, 7)):
        for L in range(1, Lm + 1):
            for s in itertools.product(range(M), repeat=L):
                w = [F(0)] * M
                for k, c in enumerate(s): w[c] = rnd(w[c] + F(1, 2 ** (k + 1)), p)
                span = max(L - s[::-1].index(c) - s.index(c) for c in set(s))
                assert (strict(w, L) == list(s)) == (span <= p or len(set(s)) == 1)


def wta(w, m):
    out = []
    for _ in range(m):
        j = max(range(len(w)), key=lambda i: w[i])
        if w[j] < F(1, 4): break     # end of an incomplete unit
        out.append(j)
        w = [2 * x for x in w]
        w[j] -= 1
    return out


@pytest.mark.parametrize("m", [2, 3, 4, 5])
def test_margin_and_end_of_unit(m):
    def fails(eps):
        return sum(wta([sum(F(1, 2 ** (k + 1)) for k, c in enumerate(s) if c == i) + g[i] * eps for i in range(3)], m) != list(s)
                   for L in range(1, m + 1) for s in itertools.product(range(3), repeat=L) for g in itertools.product((-1, 0, 1), repeat=3))
    assert fails(F(999, 1000 * 2 ** (m + 1))) == 0
    assert fails(F(1, 2 ** (m + 1))) > 0
