"""Writes the result tables (output/tables/*.tex) and in-text values (output/values.tex) from results/*.json."""
import json, math, os
import numpy as np, pandas as pd
from make_figures import J, DF, R, d11
O = f"{R}/output/tables"; os.makedirs(O, exist_ok=True); V = {}
def w(n, spec, head, rows, note=None):
    rows = [r.replace("Normalised", "Normalized").replace("neighbour", "neighbor") for r in rows]
    b = "\\begin{tabular}{%s}\n\\toprule\n%s \\\\\n\\midrule\n" % (spec, head) + "\n".join(r if r.startswith("\\") else r + " \\\\" for r in rows) + "\n\\bottomrule\n\\end{tabular}\n"
    open(f"{O}/{n}.tex", "w").write(b)
pc = lambda x, n=1: f"{100 * x:.{n}f}"
def ms(q, n=1): return f"{100 * q.mean():.{n}f} $\\pm$ {100 * q.std():.{n}f}"
def best(c, hi=True):
    v = [float(str(x).split()[0]) for x in c]; b = max(v) if hi else min(v); return [f"\\textbf{{{x}}}" if y == b else str(x) for x, y in zip(c, v)]
def grid(d, idx, col, val, keys, cols):
    p = {c: best([ms(d[(d[idx] == k) & (d[col] == c)][val]).split(" $")[0] for k in keys]) for c in cols}; return [f"{k} & " + " & ".join(p[c][i] for c in cols) for i, k in enumerate(keys)]

# E1
d = DF(J("e01")["curves"]); rows = []
for t in ("bfloat16", "float16", "float32", "float64"):
    q = d[(d.type == t) & (d.M == 8)]; p = q.p.iloc[0]
    rows.append(f"{t} & {p} & " + " & ".join(f"{pc(q[q.L == p + r].sim.iloc[0])} / {pc(q[q.L == p + r].theory.iloc[0])}" for r in (0, 1, 2, 4, 8)))
w("e01", "lcccccc", "Type & $p$ & $L=p$ & $p+1$ & $p+2$ & $p+4$ & $p+8$", rows); e = (d.sim - d.theory).abs(); V["e01max"], V["e01mean"], V["e01n"] = pc(e.max(), 2), pc(e.mean(), 2), len(e)
# E2/E3: margins
n = DF(J("e03")); b = n[n.kind == "bits"]; s = n[(n.kind == "noise")]; rows = []
for m in (4, 8, 16):
    ok = lambda q, x: q.groupby(x).exact.mean()
    q = s[(s.m == m) & (s.beta == 2)]; f = lambda L: max(k for k, v in q[q.L == L].groupby("sigma").exact.mean().items() if v >= .95)
    bm = min(k for k, v in b[b.m == m].groupby("bits").exact.mean().items() if v == 1); z = lambda x: "$%.1f\\times10^{%d}$" % (x / 10 ** np.floor(np.log10(x)), np.floor(np.log10(x)))
    rows.append(f"{m} & {z(2.0 ** -m / 2)} & {int(bm)} & {z(f(1024))} & {z(f(16384))}")
w("e03", "ccccc", "$m$ & $2^{-(m+1)}$ & Bits needed & $\\sigma_{95}$, $L=2^{10}$ & $\\sigma_{95}$, $L=2^{14}$", rows)
# E4
r = J("e04"); d = DF(r["rows"]); rows = []
for k, v in r["summary"].items():
    q = d[(d.set == k)]; y = q[q.share].sort_values("bps").iloc[0]; u = q[~q.share].bps.min(); L = f"{v['L']:,}".replace(",", "\\,")
    rows.append(f"{k} & {L} & {v['M']} & {v['flat']} & {u:.2f} & {y.bps:.2f} ({y.m}) & {v['raw']} & {v['H0']:.2f} & {v['zlib']:.2f} & {v['lzma']:.2f}"); V[f"e04{k}"] = f"{y.bps:.2f}"
w("e04", "lccccccccc", "Data & $L$ & $M$ & One-hot & No sharing & HPVC ($m$) & Fixed & $H_0$ & DEFLATE & LZMA", rows)
V["e04grow"] = f"{[g['bps'] for g in r['grow'] if g['L'] == 1048576 and g['m'] == 4][0]:.2f}"
# E5
r = J("e05"); rows = []
for i, k in enumerate(("PV column (original)", "HPVC aligned", "HPVC elastic")): rows.append(f"{k} & " + " & ".join(pc(v[i]) for v in r["inv"].values()))
w("e05", "lccccc", "Read-out & " + " & ".join(f"$L={L}$" for L in r["inv"]), rows)
# E6
K6 = ["HPVC adaptive", "HPVC elastic", "HPVC aligned", "PV column (original)", "Edit distance (list)", "DTW", "HDC", "Modern Hopfield", "3-gram cosine"]
d = DF(J("e06")["rows"]); C = [("sub", .2), ("sub", .4), ("sub", .6), ("indel", .2), ("indel", .4), ("indel", .6), ("mixed", .2), ("mixed", .4), ("mixed", .6)]
p = {c: best([ms(d[(d.method == k) & (d.channel == c[0]) & (d.e == c[1])].acc).split(" $")[0] for k in K6]) for c in C}
D = {c: [f"{100 * d[(d.method == k) & (d.channel == c[0]) & (d.e == c[1])].acc.std():.1f}" for k in K6] for c in C}
w("e06", "lccccccccc", "& \\multicolumn{3}{c}{Substitutions} & \\multicolumn{3}{c}{Insertions/deletions} & \\multicolumn{3}{c}{Mixed} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\nMethod & " + " & ".join(f"{c[1]}" for c in C), [f"{k} & " + " & ".join(f"{p[c][i]} ({D[c][i]})" for c in C) for i, k in enumerate(K6)])
# E7
r = J("e07"); d = DF(r["rows"]); d["acc"] = d.k / d.n; K = K6[:6] + ["LSTM classifier", "Transformer classifier"] + K6[6:]
w("e07", "lcccccc", "Method & 0.1 & 0.2 & 0.3 & 0.4 & 0.5 & 0.6", grid(d, "method", "e", "acc", K, (.1, .2, .3, .4, .5, .6)))
for t in ("LSTM classifier", "Transformer classifier"): V["e07" + t[0] + "s"] = f"{np.mean([x['s'] for x in r['time'] if x['method'] == t]):.0f}"
# E8
d = DF(J("e08")["rows"]); d["acc"] = d.k / d.n; K = ["HPVC adaptive", "HPVC aligned", "HPVC elastic", "PV column (original)", "Pixel nearest neighbour", "Modern Hopfield", "Hopfield (pseudo-inv.)", "Hopfield (Hebb)"]
w("e08", "lcccccc", "Method & 0 & 0.1 & 0.2 & 0.3 & 0.4 & 0.45", grid(d, "method", "p", "acc", K, (0, .1, .2, .3, .4, .45)))
# E9
r = J("e09"); I = {"DTW on trajectories": "pen, continuous", "Modified Hausdorff": "ink pixels", "Pixel cosine": "ink pixels"}
w("e09", "llcc", "Method & Input & Accuracy (\\%) & 95\\,\\% interval", [f"{k} & {I.get(k, 'pen, symbols')} & {100 * v / 400:.1f} & {100 * r['ci'][k][0]:.1f}--{100 * r['ci'][k][1]:.1f}" for k, v in sorted(r["hits"].items(), key=lambda z: -z[1])])
V["e09len"], V["e09val"] = f"{r['meanlen']:.0f}", pc(r["best"]["acc"])
# E10
d = DF(J("e10")["rows"]); K = ["HPVC vote, band 0", "HPVC vote, band 1", "8-mer index", "Fitting edit distance (list)", "HPVC elastic", "PV column (original)"]; C = [(c, e) for c in (32, 64, 128) for e in (0, .1, .2)]
p = {c: best([pc(d[(d.method == k) & (d.c == c[0]) & (d.e == c[1])].acc.mean()) for k in K]) for c in C}
w("e10", "lccccccccc", "& \\multicolumn{3}{c}{32 nt} & \\multicolumn{3}{c}{64 nt} & \\multicolumn{3}{c}{128 nt} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\nMethod & " + " & ".join(str(c[1]) for c in C), [f"{k} & " + " & ".join(p[c][i] for c in C) for i, k in enumerate(K)])
# E11
from make_figures import K11
d = d11(); T = pd.DataFrame(J("e11")["time"]).mean().to_dict(); T["HTM"] = np.mean([t["HTM"] for t in J("e11_htm")["time"]]); rows, short = [], []
for k in {x["method"] for x in J("e11_cl")["time"]}: T[k] = np.mean([x["s"] for x in J("e11_cl")["time"] if x["method"] == k])
mm = lambda q: f"{100 * q.mean():.1f} ({100 * q.std():.1f})"; R11 = {}
for k in K11:
    q = d[(d.method == k) & (d.after == 4)]; g = lambda z: z.groupby("seed"); im = d[(d.method == k) & (d.after == d.task)]
    a, l, x = g(q).sym.mean(), g(q[q.task == 4]).sym.mean(), g(q).exact.mean(); f = g(im[im.task < 4]).sym.mean() - g(q[q.task < 4]).sym.mean(); R11[k] = 100 * a.mean()
    t = T[k]; rows.append(f"{k} & {ms(l)} & {ms(a)} & {ms(x)} & {ms(f)} & " + (f"{t * 1e3:.1f}\\,ms" if t < 1 else f"{t:.0f}\\,s")); short.append(f"{k} & {mm(l)} & {mm(a)} & {mm(f)}")
w("e11", "lccccc", "Method & Last task & All tasks & Exact melodies & Forgetting & Learning time", rows); w("e11m", "lccc", "Method & Last task & All tasks & Forgetting", short)
V["e11EWCmax"] = f"{max(R11['LSTM + EWC'], R11['Transformer + EWC']):.1f}"
for k, v in (("lstm", "LSTM"), ("tr", "Transformer"), ("mamba", "Mamba"), ("ewcl", "LSTM + EWC"), ("ewct", "Transformer + EWC"), ("srl", "LSTM + small replay"), ("srt", "Transformer + small replay"), ("htm", "HTM")): V["e11" + k] = f"{R11[v]:.1f}"
# HTM search
h = DF(J("htm_search")); w("htm", "ccccc", "Cells & Threshold & Initial perm. & Punishment & Forced / free", [f"{int(r.cells)} & {int(r.th)} & {r.init} & {r.pun} & " + (lambda z: f"\\textbf{{{z}}}" if r.free30 == h.free30.max() else z)(f"{100 * r.forced30:.1f} / {100 * r.free30:.1f}") for r in h.itertuples()])
# Retrieval overview
A, B, C8, D9 = DF(J("e06")["rows"]), DF(J("e07")["rows"]), DF(J("e08")["rows"]), J("e09")["hits"]; B["acc"] = B.k / B.n; C8["acc"] = C8.k / C8.n; cols = []
KR = ["HPVC elastic", "HPVC aligned", "HPVC adaptive", "PV column (original)", "Edit distance (list)", "DTW", "HDC", "Modern Hopfield", "LSTM classifier", "Transformer classifier"]
def cell(k):
    x = [A[(A.method == k) & (A.channel == c) & (A.e == .6)].acc.mean() for c in ("sub", "indel")] + [B[(B.method == k) & (B.e == .4)].acc.mean(), C8[(C8.method == k) & (C8.p == .4)].acc.mean()]
    return [100 * v for v in x] + [100 * D9.get({"DTW": "DTW on trajectories"}.get(k, k), np.nan) / 400]
X = np.array([cell(k) for k in KR]); mx = np.nanmax(X, 0); fm = lambda v, m: "--" if np.isnan(v) else (f"\\textbf{{{v:.1f}}}" if round(v, 1) == round(m, 1) else f"{v:.1f}")
w("retr", "lccccc", "Method & Subst. & Shifts & Melodies & Letters & Omniglot", [f"{k} & " + " & ".join(fm(v, m) for v, m in zip(x, mx)) for k, x in zip(KR, X)])
V["e08al"] = pc(C8[(C8.method == "HPVC aligned") & (C8.p == .4)].acc.iloc[0]); V["e08nn"] = pc(C8[(C8.method == "Pixel nearest neighbour") & (C8.p == .4)].acc.iloc[0])
for k, n in (("L", "LSTM classifier"), ("T", "Transformer classifier")):
    V["e07%s4" % k] = pc(B[(B.method == n) & (B.e == .4)].acc.mean()); V["e07%s0" % k] = pc(B[(B.method == n) & (B.e == 0)].acc.mean()); q = [x for x in J("e07")["time"] if x["method"] == n]; V["e07%smin" % k] = f"{np.mean([x['s'] for x in q]) / 60:.0f}"; V["e07%sst" % k] = f"{min(x['curve'][-1][0] for x in q)}--{max(x['curve'][-1][0] for x in q)}"
# E12
r = J("e12"); d = DF(r["rows"] + J("e12_htm")); K = ("HPVC", "n-gram", "HTM", "LSTM", "Transformer", "Mamba"); C = (10, 30, 100, 222)
p = {c: best([ms(d[(d.method == k) & (d.n == c)].acc).split(" $")[0] for k in K]) for c in C}; D = {c: [f"{100 * d[(d.method == k) & (d.n == c)].acc.std():.1f}" for k in K] for c in C}
w("e12", "lcccc", "Method & 10 & 30 & 100 & 222", [f"{k} & " + " & ".join(f"{p[c][i]} ({D[c][i]})" for c in C) for i, k in enumerate(K)]); V["e12uni"] = pc(r["unigram"])
# E13
d = DF(J("e13")); K = ("HPVC aligned", "HPVC elastic", "LCS, dynamic programming", "Edit distance (list)", "DTW"); q = d[d.kind == "len"]; z = d[d.kind == "N"]; C = (32, 128, 512, 2048); g = lambda x: f"{x:.2f}" if x < 10 else f"{x:.0f}"
w("e13", "lccccc", "& \\multicolumn{4}{c}{\\textmu s per stored sequence, $L=$} & ms per query, \\\\\nRead-out & " + " & ".join(map(str, C)) + " & 50\\,000 stored", [f"{k} & " + " & ".join(g(q[(q.method == k) & (q.L == c)].us.iloc[0]) for c in C) + " & " + g(z[(z.method == k) & (z.N == 50000)].ms.iloc[0]) for k in K])
f = lambda k, c: q[(q.method == k) & (q.L == c)].us.iloc[0]
for c in (32, 128, 2048): V[f"e13sp{c}"] = f"{f('LCS, dynamic programming', c) / f('HPVC elastic', c):.0f}"
V["e13q"] = f"{z[(z.method == 'HPVC elastic') & (z.N == 50000)].ms.iloc[0]:.1f}"; V["e13lev"] = f"{f('Edit distance (list)', 2048) / f('HPVC elastic', 2048):.0f}"
# E14
d = DF(J("e14")); q = d[d.kind == "readout"].groupby("method").acc; o = q.mean().sort_values(ascending=False); N = lambda s: "Elastic, $2\\ell/(|q|+L)$" if s.startswith("Full") else s.replace("|q|", "$|q|$").replace("by L ", "by $L$ ")
w("e14", "lcc", "Read-out & Accuracy (\\%) & Loss (points)", [f"{N(k)} & {ms(q.get_group(k))} & {100 * (o.iloc[0] - o[k]):.1f}" for k in o.index])
# E15
z = J("e15"); e = {r["b"]: 100 * r["exact"] for r in z["big"]}; first = lambda v: min(b for b in e if e[b] >= v)
V.update(e15half=first(50), e15all=first(100), e15total=f"{z['total']:,}".replace(",", "\\,"), e15fixed=f"{math.ceil(z['digits_fixed']):,}".replace(",", "\\,"), e15years=f"{math.floor((z['digits_fixed'] - 11) / 100) * 100:,}".replace(",", "\\,"), e15min=z["Lmin"], e15max=z["Lmax"])
w("e15", "cccc", "Digits & Year & Flat column & HPVC, $m=4$", [f"{b} & {'--' if b < 11 else ('today' if b == 11 else '+' + str(b - 11))} & {e[b]:.1f} & {100 * z['hpvc4']:.1f}" for b in (4, 11, 16, 21, 31, 41, 61, 81, first(100))])
# E16
d = DF(J("e16")); g = d.groupby(["method", "steps"]); mu = g[["recall", "unseen", "val"]].mean() * 100; sd = g[["recall", "unseen"]].std() * 100
sb = mu.loc["LSTM, blocks"].val.idxmax(); ja = mu.loc["LSTM, all data"].val.idxmax(); cb = d[d.method == "HPVC + LSTM"]; f1 = lambda x: f"{x:.1f}"
V.update(e16hR=f1(mu.loc["HPVC"].recall.iloc[0]), e16hG=f1(mu.loc["HPVC"].unseen.iloc[0]), e16sR=f1(mu.loc["LSTM, blocks"].recall[sb]), e16sG=f1(mu.loc["LSTM, blocks"].unseen[sb]), e16jS=ja, e16jR=f1(mu.loc["LSTM, all data"].recall[ja]), e16jG=f1(mu.loc["LSTM, all data"].unseen[ja]),
    e16jRR=f1(mu.loc["LSTM, all data"].recall[1600]), e16jGG=f1(mu.loc["LSTM, all data"].unseen[1600]), e16cR=f1(100 * cb.recall.mean()), e16combG=f1(100 * cb.unseen.mean()), e16cues=(lambda c: f"{int(c.min())}--{int(c.max())}" if c.min() < c.max() else f"{int(c.min())}")(d.cues.dropna()))
rw = [("HPVC", "--", 100 * d[d.method == "HPVC"].recall, 100 * d[d.method == "HPVC"].unseen)] + [(k, st, 100 * g.get_group((k, st)).recall, 100 * g.get_group((k, st)).unseen) for k in ("LSTM, blocks", "LSTM, all data") for st in mu.loc[k].index] + [("HPVC + LSTM", "/".join(map(str, sorted(set(cb.steps)))), 100 * cb.recall, 100 * cb.unseen)]
w("e16", "lccc", "System & Steps & Recall & Prediction", [f"{k} & {st} & {a.mean():.1f} ({a.std():.1f}) & {b.mean():.1f} ({b.std():.1f})" for k, st, a, b in rw])
# E17
z = J("e17"); t = DF(z["time"]); p = DF(z["pred"]); T = 10 * 3600 * 16 * 365.25 * 80; k = t.s.iloc[-1] / t.symbols.iloc[-1] * T; sl, ic = np.polyfit(np.log10(p.n), p.acc, 1); ac = 100 * p.groupby("n").acc.mean()
V.update(e17slope=f"{z['slope']:.2f}", e17life=f"{k:.0f}", e17ten=f"{k / 32:.1f}", e17gap=f"{k / 32 / .1:.0f}", e17t30=f"{t.s.iloc[-1]:.2f}", e17gain=f1(100 * sl), e17a3=f1(ac.iloc[0]), e17a6=f1(ac.iloc[-1]), e17alife=f"{100 * (ic + sl * np.log10(T)):.0f}", e17gb=f"{float(V['e04Text']) * T / 8e9:.0f}")
P10 = lambda x: f"$10^{{{int(np.log10(x) + .01)}}}$" if abs(np.log10(x) - round(np.log10(x))) < .01 else "$3\\times10^7$"
w("e17", "lc@{\\qquad}lc", "Symbols & Query (ms) & & Characters & Accuracy (\\%)".replace("& & Char", "& Char"), [f"{P10(a.symbols)} & {1e3 * a.s:.3g} & " + (f"{P10(n)} & {100 * p[p.n == n].acc.mean():.1f} ({100 * p[p.n == n].acc.std():.1f})" if n else "& ") for a, n in zip(t.itertuples(), [1000, 10000, 100000, 1000000, None])])
open(f"{R}/output/values.tex", "w").write("\\makeatletter\\def\\V#1{\\@ifundefined{V@#1}{\\textbf{??}}{\\csname V@#1\\endcsname}}\n" + "".join(f"\\@namedef{{V@{k}}}{{{v}}}\n" for k, v in V.items()) + "\\makeatother\n"); print(V)
