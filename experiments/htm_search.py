"""HTM hyper-parameter search on 16 development melodies (order 1199, not a test order of E11).
Every configuration is scored by free-running recall and teacher-forced accuracy after 30 passes."""
from e11c_cl import *
import itertools
from pvc.baselines import HTM
S = tasks(1199)[0]
def score(kw):
    t = time.time(); h = HTM(M, seg_cap=60000, seed=99, **kw); out = dict(kw)
    for P, n in ((10, 10), (30, 20)):
        h.fit(S, n); tf, fr = [], []
        for s in S:
            h.reset()
            for i, c in enumerate(s):
                if i >= CUE: tf.append(v.argmax() == c)
                v = h.step(c, False)
            y = list(s[:CUE]); h.reset()
            for c in y: v = h.step(c, False)
            while len(y) < 48: y.append(int(v.argmax())); v = h.step(y[-1], False)
            fr.append(np.mean(np.array(y)[CUE:] == s[CUE:]))
        out[f"forced{P}"], out[f"free{P}"] = np.mean(tf), np.mean(fr)
    out["s"] = time.time() - t; print({k: round(float(v), 3) for k, v in out.items()}, flush=True); return out
if __name__ == "__main__":
    G = [dict(cells=c, th=t, pun=p, init=i, inc=n) for c, t, p, (i, n) in itertools.product((16, 32), (8, 12), (.001, .004, .01), ((.31, .15), (.5, .15)))]
    r = [score(g) for g in G]
    save("htm_search", r)
