"""Public data sets and corruption channels."""
import json, os, re
import numpy as np

D = os.path.join(os.path.dirname(__file__), "..", "data")


def melodies(min_len=24):
    """Soprano pitch-change sequences of the 382 Bach chorales, duplicates removed.
    Returns {split: [int arrays]}, alphabet size."""
    d = json.load(open(f"{D}/Jsb16thSeparated.json"))
    raw, seen = {}, set()
    for sp in ("train", "valid", "test"):
        raw[sp] = []
        for c in d[sp]:
            x = [int(r[0]) for r in c if r[0] and r[0] > 0]
            x = tuple(p for i, p in enumerate(x) if i == 0 or p != x[i - 1])
            if len(x) >= min_len and x not in seen:
                seen.add(x)
                raw[sp].append(x)
    v = sorted({p for sp in raw.values() for s in sp for p in s})
    ix = {p: i for i, p in enumerate(v)}
    return {k: [np.array([ix[p] for p in s]) for s in q] for k, q in raw.items()}, len(v)


def text():
    t = open(f"{D}/input.txt").read()
    v = sorted(set(t))
    ix = {c: i for i, c in enumerate(v)}
    return np.array([ix[c] for c in t]), len(v)


def dna():
    t = open(f"{D}/NC_000932.gb").read().split("ORIGIN")[-1]
    t = re.sub("[^acgt]", "", t.split("//")[0])
    return np.array(["acgt".index(c) for c in t]), 4


def corrupt(s, M, ps, pi, pd, rng):
    """Independent substitution / insertion / deletion channel."""
    out = []
    for c in s:
        if rng.random() < pi:
            out.append(rng.integers(M))
        if rng.random() < pd:
            continue
        out.append((c + rng.integers(1, M)) % M if rng.random() < ps else c)
    return np.array(out if out else [s[0]], dtype=np.int64)


def pad_np(seqs):
    L = np.array([len(s) for s in seqs])
    X = np.full((len(seqs), L.max()), -1, dtype=np.int64)
    for i, s in enumerate(seqs):
        X[i, : len(s)] = s
    return X, L


def wilson(k, n, z=1.959964):
    p = k / n
    c = (p + z * z / 2 / n) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return c - h, c + h
