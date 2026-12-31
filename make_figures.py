"""Draws every figure of the paper from results/*.json."""
import json, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
R = os.path.dirname(os.path.abspath(__file__)); J = lambda n: json.load(open(f"{R}/results/{n}.json")); DF = lambda x: pd.DataFrame(x)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "lines.linewidth": 1.2, "lines.markersize": 3.6, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": .02, "axes.titlelocation": "left", "legend.handlelength": 2.2, "legend.labelspacing": .3, "legend.columnspacing": 1})
W1, H = 3.45, 2.0
ST = {"HPVC elastic": ("#C8322B", "o", "-"), "HPVC adaptive": ("#7B1E5B", "d", "-"), "HPVC": ("#C8322B", "o", "-"), "HPVC, no start symbol": ("#E08A2E", "s", "-"), "HPVC aligned": ("#E08A2E", "s", "-"), "PV column (original)": ("#111111", "v", ":"), "Edit distance (list)": ("#3B6FB6", "D", "--"), "LCS, dynamic programming": ("#777777", "P", "-."),
      "DTW": ("#4B9B8E", "^", "--"), "HDC": ("#8A62A8", "<", "-."), "Modern Hopfield": ("#9A7B4F", ">", "-."), "3-gram cosine": ("#7A8B99", "X", ":"), "LSTM classifier": ("#5C9BD1", "*", "-"), "Transformer classifier": ("#274B73", "p", "-"),
      "LSTM": ("#5C9BD1", "*", "-"), "LSTM + full replay": ("#5C9BD1", "D", ":"), "Transformer": ("#274B73", "p", "-"), "Mamba": ("#6BAF6B", "h", "-"), "HTM": ("#8A62A8", "<", "-."), "n-gram": ("#7A8B99", "X", "--"), "8-gram": ("#7A8B99", "X", "--"),
      "LSTM + EWC": ("#5C9BD1", "v", "--"), "LSTM + small replay": ("#5C9BD1", "s", "-."), "Transformer + EWC": ("#274B73", "v", "--"), "Transformer + small replay": ("#274B73", "s", "-."),
      "Pixel nearest neighbour": ("#3B6FB6", "D", "--"), "Hopfield (Hebb)": ("#BBBBBB", "P", ":"), "Hopfield (pseudo-inv.)": ("#4B9B8E", "^", "--"), "HPVC vote, band 0": ("#E08A2E", "s", "-"), "HPVC vote, band 1": ("#C8322B", "o", "-"), "8-mer index": ("#7A8B99", "X", ":"), "Fitting edit distance (list)": ("#3B6FB6", "D", "--")}
def sty(k): c, m, l = ST[k]; return dict(color=c, marker=m, ls=l, zorder=5 if k.startswith("HPVC") else 3)
def new(w=W1, h=H, n=1, **k): return plt.subplots(1, n, figsize=(w, h), layout="constrained", **k)
os.makedirs(f"{R}/output/figures", exist_ok=True)
def out(f, n): f.savefig(f"{R}/output/figures/{n}.pdf"); plt.close(f)
def leg(f, a, n=3, **k): h, l = a.get_legend_handles_labels(); f.legend(h, l, loc="outside lower center", ncols=n, **k)
def ci(g):
    """Half-width of the t-based 95 % interval of the mean over seeds."""
    from scipy.stats import t; n = g.count(); return t.ppf(.975, np.maximum(n - 1, 1)) * g.std() / np.sqrt(n)
def lines(a, d, x, y, keys, unit="seed", scale=100):
    for k in keys:
        q = d[d.method == k].groupby(x)[y]; a.errorbar(q.mean().index, scale * q.mean(), scale * ci(q).fillna(0), capsize=1.5, elinewidth=.6, label=k, **sty(k))

def schematic():
    f, a = plt.subplots(figsize=(7.1, 2.55)); a.set_xlim(0, 71); a.set_ylim(0, 25.5); a.axis("off")
    T = lambda x, y, s, **k: a.text(x, y, s, **({"ha": "center", "va": "center", "fontsize": 7.5} | k))
    T(.3, 24.6, "(a) Flat place-value column", ha="left", fontsize=8.5); w = [("a", "10001 00", ".53125"), ("p", "01100 00", ".37500"), ("l", "00010 00", ".06250"), ("u", "00000 10", ".01562"), ("d", "00000 01", ".00781")]
    for k, c in enumerate("applaud"): T(4.2 + 1.9 * k, 21.6, c, color="#C8322B", fontsize=9); T(4.2 + 1.9 * k, 19.9, rf"$2^{{-{k+1}}}$", fontsize=6)
    for i, (c, b, v) in enumerate(w):
        y = 17 - 3 * i; a.add_patch(Circle((1.4, y), 1.05, fc="white", ec="#333", lw=.8)); T(1.4, y, c)
        for k, z in enumerate(b.replace(" ", "")): a.add_patch(plt.Rectangle((3.35 + 1.9 * k, y - .9), 1.7, 1.8, fc="#C8322B" if z == "1" else "#EEE", ec="white")); T(4.2 + 1.9 * k, y, z, fontsize=6.5, color="white" if z == "1" else "#555")
        T(19.1, y, v, fontsize=6.5)
    T(19.1, 20, "$w_i$"); T(10, 1.6, "digits of $w_i$ = positions of symbol $i$", fontsize=7)
    x0 = 25; T(x0, 24.6, "(b) Hierarchy of short columns ($m$ = 4)", ha="left", fontsize=8.5)
    def unit(x, y, s, col, w=5.4): a.add_patch(FancyBboxPatch((x - w / 2, y - 1.2), w, 2.4, boxstyle="round,pad=0,rounding_size=.5", fc=col, ec="#333", lw=.7)); T(x, y, s, fontsize=7)
    xs = [x0 + 3 + 6 * i for i in range(4)]; ch = ["the ", "cat ", "the ", "dog."]
    for x, c in zip(xs, ch):
        for k, z in enumerate(c): T(x - 2 + 1.35 * k, 2.6, z.replace(" ", "␣") if False else (z if z != " " else "_"), fontsize=8)
    u = [(xs[0], "$u_1$"), (xs[1], "$u_2$"), (xs[3], "$u_3$")]
    for x, s in u: unit(x, 9, s, "#F7D9B8")
    unit(x0 + 12, 17.5, "$v_1$: $u_1u_2u_1u_3$", "#F2B5B0", 11)
    for x, t in zip(xs, (xs[0], xs[1], xs[0], xs[3])): a.annotate("", (t, 7.7), (x, 3.9), arrowprops=dict(arrowstyle="->", lw=.7, color="#666", ls="--" if x != t else "-"))
    for (x, _), l in zip(u, ("$2^{-1}+2^{-3}$", "$2^{-2}$", "$2^{-4}$")): a.annotate("", (x0 + 12 + (x - x0 - 12) * .3, 16.2), (x, 10.3), arrowprops=dict(arrowstyle="->", lw=.8, color="#333")); T((x + x0 + 12 + (x - x0 - 12) * .3) / 2 + (-3.4 if x < x0 + 8 else 1.6), 13.4, l, fontsize=6.5)
    T(xs[2], 9, "shared", fontsize=6.5, color="#666", style="italic"); T(x0 + 12, 20.6, "each weight has at most $m$ digits", fontsize=7)
    x1 = 52.5; T(x1, 24.6, "(c) Weights as match masks", ha="left", fontsize=8.5)
    for i, (h, s) in enumerate((("cue symbol $q_t$", "#EEE"), ("mask $B=2^m w_{q_t}$ (reversed)", "#F7D9B8"), (r"$V\leftarrow (V+(V\wedge B))\vee(V\wedge\overline{B})$", "#F2B5B0"), ("zeros of $V$ = LCS length", "#EEE"))):
        a.add_patch(FancyBboxPatch((x1, 18.6 - 5.2 * i), 18, 3, boxstyle="round,pad=0,rounding_size=.5", fc=s, ec="#333", lw=.7)); T(x1 + 9, 20.1 - 5.2 * i, h, fontsize=7.2)
        if i < 3: a.annotate("", (x1 + 9, 16.4 - 5.2 * i), (x1 + 9, 18.6 - 5.2 * i), arrowprops=dict(arrowstyle="->", lw=.8))
    out(f, "schematic")

def e01():
    d = DF(J("e01")["curves"]); f, a = new(); C = {"bfloat16": ("#8A62A8", "^"), "float16": ("#4B9B8E", "s"), "float32": ("#3B6FB6", "D"), "float64": ("#C8322B", "o")}
    for t, (c, m) in C.items():
        q = d[(d.type == t) & (d.M == 8)]; a.plot(q.L - q.p, 100 * q.theory, color=c, lw=1); a.plot(q.L - q.p, 100 * q.sim, m, color=c, label=f"{t} ($p$={q.p.iloc[0]})", mfc="none", ms={"bfloat16": 7, "float16": 5.5, "float32": 4, "float64": 2.5}[t])
    a.set(xlabel="Excess length $L-p$ (symbols)", ylabel="Exact recall (%)"); a.legend(); out(f, "e01_types")
    f, a = new()
    for M, c, m in zip((2, 4, 8, 26, 64), ("#111111", "#8A62A8", "#C8322B", "#E08A2E", "#3B6FB6"), "ovsD^"):
        q = d[(d.type == "float64") & (d.M == M)]; a.plot(q.L, 100 * q.theory, color=c, lw=1); a.plot(q.L, 100 * q.sim, m, color=c, mfc="none", label=f"$M$={M}")
    a.set(xlabel="Sequence length $L$ (symbols)", ylabel="Exact recall (%)"); a.legend(ncols=2); out(f, "e01_alphabet")

def e02():
    d = DF(J("e02")["rows"]); f, a = new()
    for b, c, m in zip((2.25, 2.5, 3, 4, 8), ("#E08A2E", "#8A62A8", "#C8322B", "#4B9B8E", "#3B6FB6"), "vs oD^".replace(" ", "")):
        q = d[d.beta == b]; a.plot(q.eps, q.theory, color=c, lw=1); a.plot(q.eps, q.worst, m, color=c, mfc="none", label=rf"$\beta$={b:g}")
    a.set(xscale="log", xlabel=r"Bound on the weight error $\varepsilon$", ylabel="Worst recalled prefix"); a.legend(ncols=2); out(f, "e02_worst")
    f, a = new(); p = d.pivot(index="beta", columns="eps", values="mean"); im = a.imshow(p.values, aspect="auto", cmap="viridis", origin="lower"); a.set_yticks(range(len(p)), [f"{b:g}" for b in p.index]); a.set_xticks(range(0, p.shape[1], 2), [f"$10^{{{int(round(np.log10(e)))}}}$" for e in p.columns[::2]])
    a.set(xlabel=r"Weight error $\varepsilon$", ylabel=r"Expansion base $\beta$"); a.spines[:].set_visible(False); f.colorbar(im, label="Mean recalled prefix"); out(f, "e02_mean")

def e03():
    d = DF(J("e03")); q = d[d.kind == "len"]; f, a = new()
    g = q[q.model == "flat"].groupby("L").acc.mean(); a.plot(g.index, 100 * g, label="Flat column (float64)", **sty("PV column (original)")); g = q[(q.model == "hpvc")].groupby("L").exact.min(); a.plot(g.index, 100 * g, label="HPVC, $m$ = 8, 16 and 32", **sty("HPVC"))
    a.axvline(53, color="#999", lw=.7, ls="--"); a.text(58, 62, "$p$ = 53", fontsize=7, color="#555"); a.set(xscale="log", xlabel="Sequence length $L$ (symbols of text)", ylabel="Symbols recalled (%)"); a.legend(loc="center right"); out(f, "e03_length")
    f, a = new(); n = d[(d.kind == "noise") & (d.L == 16384)]
    for (m, b), c, k in zip(((4, 2), (8, 2), (16, 2), (4, 3), (8, 3)), ("#C8322B", "#E08A2E", "#8A62A8", "#3B6FB6", "#4B9B8E"), "osv^D"):
        g = n[(n.m == m) & (n.beta == b)].groupby("sigma")[["exact", "bound"]].mean(); a.plot(g.index, 100 * g.bound, color=c, lw=.9, ls="-" if b == 2 else "--"); a.plot(g.index, 100 * g.exact, k, color=c, mfc="none", label=rf"$m$={m}, $\beta$={b}")
    a.set(xscale="log", xlabel=r"Standard deviation of the weight noise $\sigma$", ylabel="Exact recall (%)"); leg(f, a, 3); out(f, "e03_noise")
    f, a = new()
    for m, c, k in zip((4, 8, 12, 16), ("#C8322B", "#E08A2E", "#4B9B8E", "#3B6FB6"), "osD^"):
        g = d[(d.kind == "bits") & (d.m == m)].groupby("bits").acc.mean(); a.plot(g.index, 100 * g, marker=k, color=c, label=f"$m$={m}"); a.axvline(m, color=c, lw=.6, ls=":")
    a.set(xlabel="Weight resolution (bits)", ylabel="Symbols recalled (%)", xticks=range(2, 19, 2)); a.legend(loc="center right", bbox_to_anchor=(1, .45)); out(f, "e03_bits")

def e04():
    r = J("e04"); d = DF(r["rows"]); f, a = new(); S = dict(zip(("Text", "DNA", "Melody", "Random"), (("#C8322B", "o"), ("#3B6FB6", "D"), ("#E08A2E", "s"), ("#777777", "^"))))
    for s, (c, m) in S.items():
        for sh, l in ((True, "-"), (False, ":")): q = d[(d.set == s) & (d.share == sh)]; a.plot(q.m, q.bps, ls=l, marker=m, color=c, mfc=c if sh else "none", label=s if sh else None)
    a.plot([], [], "k:", marker="o", mfc="none", label="no sharing"); a.set(xscale="log", xlabel="Unit length $m$ (symbols)", ylabel="Storage (bit/symbol)", ylim=(0, 27)); a.set_xticks([2, 4, 8, 16, 32], ["2", "4", "8", "16", "32"]); a.minorticks_off(); leg(f, a, 5); out(f, "e04_unit")
    g = DF(r["grow"]); f, a = new()
    for m, c, k in zip((2, 4, 8), ("#C8322B", "#E08A2E", "#3B6FB6"), "osD"): q = g[g.m == m]; a.plot(q.L, q.bps, marker=k, color=c, label=f"$m$={m}")
    a.axhline(7, color="#777", lw=.8, ls="--"); a.text(1100, 7.2, "fixed-length code, 7 bit", fontsize=7, color="#555"); a.set(xscale="log", xlabel="Stored text (symbols)", ylabel="Storage (bit/symbol)", ylim=(6, 16)); a.legend(loc="lower left", bbox_to_anchor=(0, .2)); out(f, "e04_growth")

def e05():
    r = J("e05"); f, ax = new(7.1, 1.75, 3, sharey=True); x = np.arange(1, r["L"] + 1)
    for a, k, t in zip(ax, ("sub", "ins", "del"), ("One substitution", "One insertion", "One deletion")):
        for i, n in enumerate(("PV column (original)", "HPVC aligned", "HPVC elastic")): m, s = np.array(r["res"][k]["mean"])[i], np.array(r["res"][k]["sd"])[i]; a.plot(x, m, label=n, markevery=3, **sty(n)); a.fill_between(x, m - s, np.minimum(m + s, 1), color=ST[n][0], alpha=.12, lw=0)
        a.set_title(t); a.set(xlabel="Position of the error", ylim=(0, 1.05))
    ax[0].set_ylabel("Similarity to the source"); leg(f, ax[0], 3); out(f, "e05_primacy")

K6 = ["HPVC adaptive", "HPVC elastic", "HPVC aligned", "PV column (original)", "Edit distance (list)", "DTW", "HDC", "Modern Hopfield", "3-gram cosine"]
def e06():
    d = DF(J("e06")["rows"]); f, ax = new(7.1, 2.25, 3, sharey=True)
    for a, c, t in zip(ax, ("sub", "indel", "mixed"), ("Substitutions", "Insertions and deletions", "Mixed")): lines(a, d[d.channel == c], "e", "acc", K6); a.set_title(t); a.set(xlabel="Error rate")
    ax[0].set_ylabel("Correct retrieval (%)"); leg(f, ax[0], 5); out(f, "e06_channels")
def e07():
    d = DF(J("e07")["rows"]); d["acc"] = d.k / d.n; f, a = new(h=2.7); lines(a, d, "e", "acc", K6[:6] + ["LSTM classifier", "Transformer classifier"] + K6[6:]); a.set(xlabel="Error rate of the query", ylabel="Correct retrieval (%)"); leg(f, a, 2); out(f, "e07_melody")

def e08():
    I = np.load(f"{R}/results/e08_letters.npz")["I"]; rng = np.random.default_rng(0); P = (0, .2, .3, .4, .45, .5); f, ax = plt.subplots(3, 6, figsize=(W1, 1.85), layout="constrained")
    for r, i in enumerate((0, 6, 18)):
        for c, p in enumerate(P):
            ax[r, c].imshow(I[i] ^ (rng.random((50, 50)) < p), cmap="gray_r", interpolation="nearest"); ax[r, c].set(xticks=[], yticks=[]); ax[r, c].spines[:].set_visible(True)
            if r == 0: ax[r, c].set_title(f"$\\rho$={p:g}", loc="center", fontsize=7)
    out(f, "e08_examples"); r = J("e08"); d = DF(r["rows"]); f, a = new(h=2.35)
    for k in ("HPVC adaptive", "HPVC aligned", "HPVC elastic", "PV column (original)", "Pixel nearest neighbour", "Modern Hopfield", "Hopfield (pseudo-inv.)", "Hopfield (Hebb)"):
        q = d[d.method == k]; y = q.k / q.n; e = np.abs(np.array(q.ci.tolist()).T - y.values); a.errorbar(q.p, 100 * y, 100 * e, capsize=1.5, elinewidth=.6, label=k.replace("neighbour", "neighbor"), **sty(k))
    a.axhline(100 / 26, color="#999", lw=.6); a.text(.005, 9, "chance", fontsize=6.5, color="#555"); a.set(xlabel=r"Pixel flip probability $\rho$", ylabel="Correct letters (%)"); leg(f, a, 2); out(f, "e08_noise")
    g = DF(r["geo"]); g["acc"] = 100 * g.k / g.n; f, ax = new(W1, 1.75, 3, sharey=True)
    for a, (k, t) in zip(ax, (("HPVC adaptive", "HPVC adaptive"), ("HPVC elastic", "HPVC elastic"), ("Pixel nearest neighbour", "Pixel NN"))):
        p = g[g.method == k].pivot(index="scale", columns="shift", values="acc"); a.imshow(p.values, cmap="Blues", vmin=0, vmax=100, origin="lower", aspect="auto"); a.set_title(t); a.spines[:].set_visible(False)
        for i in range(4):
            for j in range(4): a.text(j, i, f"{p.values[i, j]:.0f}", ha="center", va="center", fontsize=6.5, color="white" if p.values[i, j] > 60 else "black")
        a.set_xticks(range(4), p.columns); a.set_yticks(range(4), [f"{v:g}" for v in p.index])
    ax[1].set_xlabel("Shift (pixels)"); ax[0].set_ylabel("Scale"); out(f, "e08_geometry")

def e09():
    r = J("e09"); O = sorted(r["hits"], key=r["hits"].get); f, a = new(h=1.9)
    for i, k in enumerate(O):
        p = 100 * r["hits"][k] / 400; c = np.array(r["ci"][k]) * 100; a.errorbar(p, i, xerr=[[p - c[0]], [c[1] - p]], fmt="o", color="#C8322B" if k.startswith("HPVC") else "#555", capsize=2, ms=4.5)
    a.axvline(5, color="#999", lw=.7, ls="--"); a.text(6, len(O) - 1.1, "chance", fontsize=7, color="#555"); a.set_yticks(range(len(O)), O); a.set(xlabel="20-way one-shot accuracy (%)", xlim=(0, 75)); a.grid(axis="x", lw=.3); out(f, "e09_accuracy")
    v = DF(r["val"]); f, a = new(h=1.8)
    for n, c, m in zip((6, 8, 12), ("#3B6FB6", "#C8322B", "#E08A2E"), "DoS".lower()): q = v[(v.nd == n)].groupby("grid").acc.max(); a.plot(q.index, 100 * q, marker=m, color=c, label=f"{n} directions")
    a.set(xlabel="Location grid (cells per side)", ylabel="Validation accuracy (%)", xticks=range(1, 6)); a.legend(); out(f, "e09_validation")

K10 = ["HPVC vote, band 0", "HPVC vote, band 1", "8-mer index", "Fitting edit distance (list)"]
def e10():
    d = DF(J("e10")["rows"]); f, a = new(h=2.2); lines(a, d[d.c == 64], "e", "acc", K10); a.set(xlabel="Error rate of the fragment (64 nt)", ylabel="Correct segment (%)"); leg(f, a, 2); out(f, "e10_error")
    f, a = new(h=2.2); lines(a, d[d.e == .1], "c", "acc", K10); a.set(xscale="log", xlabel="Fragment length (nt), error rate 0.1", ylabel="Correct segment (%)"); a.set_xticks([16, 32, 64, 128], ["16", "32", "64", "128"]); a.minorticks_off(); leg(f, a, 2); out(f, "e10_length")

K11 = ["HPVC", "HPVC, no start symbol", "8-gram", "HTM", "LSTM", "LSTM + EWC", "LSTM + small replay", "LSTM + full replay", "Transformer", "Transformer + EWC", "Transformer + small replay", "Mamba"]
def d11(): return DF(J("e11")["rows"] + J("e11_htm")["rows"] + J("e11_cl")["rows"])
def e11():
    d = d11(); f, a = new(h=2.9)
    for k in K11: q = d[(d.method == k) & (d.task == 0)].groupby("after").sym; a.errorbar(q.mean().index + 1, 100 * q.mean(), 100 * ci(q), capsize=1.5, elinewidth=.6, label=k, **sty(k))
    a.set(xlabel="Number of tasks stored", ylabel="Recall of task 1 (%)", xticks=range(1, 6)); leg(f, a, 2); out(f, "e11_forgetting")
    f, a = new(h=2.25); q = d.groupby(["method", "after", "seed"]).sym.mean().reset_index()
    for k in K11: g = q[q.method == k].groupby("after").sym; a.errorbar(g.mean().index + 1, 100 * g.mean(), 100 * ci(g), capsize=1.5, elinewidth=.6, label=k, **sty(k))
    a.set(xlabel="Number of tasks stored", ylabel="Recall of all stored tasks (%)", xticks=range(1, 6)); leg(f, a, 3); out(f, "e11_average")
def e12():
    r = J("e12"); d = DF(r["rows"] + J("e12_htm")); f, a = new(h=2.25)
    for k in ("HPVC", "n-gram", "HTM", "LSTM", "Transformer", "Mamba"): q = d[d.method == k].groupby("n").acc; a.errorbar(q.mean().index, 100 * q.mean(), 100 * ci(q), capsize=1.5, elinewidth=.6, label=k, **sty(k))
    a.axhline(100 * r["unigram"], color="#999", lw=.7, ls="--"); a.text(11, 100 * r["unigram"] + .6, "most frequent note", fontsize=6.5, color="#555"); a.set(xscale="log", xlabel="Number of stored chorales", ylabel="Next-note accuracy (%)"); a.set_xticks([10, 30, 100, 222], ["10", "30", "100", "222"]); a.minorticks_off(); leg(f, a, 3); out(f, "e12_prediction")
def e13():
    d = DF(J("e13")); K = ["HPVC elastic", "HPVC aligned", "LCS, dynamic programming", "Edit distance (list)", "DTW"]
    for kind, x, y, xl, yl, n in (("len", "L", "us", "Sequence length $L$ (symbols)", "Time per stored sequence (µs)", "e13_length"), ("N", "N", "ms", "Library size (sequences of 64 symbols)", "Time per query (ms)", "e13_library")):
        f, a = new(h=2.2)
        for k in K: q = d[(d.kind == kind) & (d.method == k)]; a.plot(q[x], q[y], label=k, **sty(k))
        a.set(xscale="log", yscale="log", xlabel=xl, ylabel=yl); leg(f, a, 2); out(f, n)
def e14():
    d = DF(J("e14")); q = d[d.kind == "readout"].groupby("method").acc; o = q.mean().sort_values(); f, a = new(h=1.75)
    s = ci(q); a.errorbar(100 * o, range(len(o)), xerr=100 * s[o.index], fmt="o", color="#555", capsize=2); a.set_yticks(range(len(o)), [n.replace("2LCS/(|q|+L)", "$2\\ell/(|q|+L)$").replace("|q|", "$|q|$") if "2LCS" not in n else "Elastic, $2\\ell/(|q|+L)$" for n in (z.replace("Normalised", "Normalized") for z in o.index)]); a.set(xlabel="Correct retrieval (%)", xlim=(30, 102)); a.grid(axis="x", lw=.3); out(f, "e14_readout")
    f, a = new(h=2.0); g = d[d.kind == "digit"]
    for k in ("HPVC elastic", "HPVC aligned", "PV column (original)"): q = g[g.method == k].groupby("x").acc; a.errorbar(np.maximum(q.mean().index, 3e-4), 100 * q.mean(), 100 * ci(q), capsize=1.5, elinewidth=.6, label=k, **sty(k))
    a.set(xscale="log", xlabel="Probability of a digit-read error", ylabel="Correct retrieval (%)", ylim=(0, 104)); a.set_xticks([3e-4, 1e-3, 1e-2, 1e-1], ["0", "$10^{-3}$", "$10^{-2}$", "$10^{-1}$"]); a.minorticks_off(); leg(f, a, 3, columnspacing=.6, handlelength=1.6); out(f, "e14_digits")
    f, a = new(); g = d[d.kind == "size"]
    for k, c, m in zip(("0.30", "0.45", "0.60"), ("#C8322B", "#E08A2E", "#3B6FB6"), "osD"): q = g[g.method == k].groupby("x").acc; a.errorbar(q.mean().index, 100 * q.mean(), 100 * ci(q), capsize=1.5, elinewidth=.6, marker=m, color=c, label=f"error rate {k}")
    a.set(xscale="log", xlabel="Number of stored sequences", ylabel="Correct retrieval (%)", ylim=(80, 101)); a.legend(loc="lower left"); out(f, "e14_size")

def tag(axs):
    for a, t in zip(axs, "abcd"): a.set_title(f"({t})", fontweight="bold", loc="left", x=-.2)
def main_theory():
    f, ax = new(7.16, 2.05, 4); a = ax[0]; d = DF(J("e01")["curves"])
    for t, c, m, z in zip(("bfloat16", "float16", "float32", "float64"), ("#8A62A8", "#4B9B8E", "#3B6FB6", "#C8322B"), "^sDo", (6.5, 5, 3.6, 2.2)):
        q = d[(d.type == t) & (d.M == 8)]; a.plot(q.L - q.p, 100 * q.theory, color="#777", lw=.8); a.plot(q.L - q.p, 100 * q.sim, m, color=c, mfc="none", ms=z, label=t)
    a.set(xlabel="Excess length $L-p$", ylabel="Exact recall (%)"); a.legend()
    a = ax[1]; d = DF(J("e02")["rows"])
    for b, c, m in zip((2.25, 3, 4, 8), ("#E08A2E", "#C8322B", "#4B9B8E", "#3B6FB6"), "vsD^"): q = d[d.beta == b]; a.plot(q.eps, q.theory, color=c, lw=.9); a.plot(q.eps, q.worst, m, color=c, mfc="none", label=rf"$\beta$={b:g}")
    a.set(xscale="log", xlabel=r"Weight error $\varepsilon$", ylabel="Worst recalled prefix"); a.legend()
    a = ax[2]; d = DF(J("e03")); q = d[d.kind == "len"]; g = q[q.model == "flat"].groupby("L").acc.mean(); a.plot(g.index, 100 * g, label="Flat column", **sty("PV column (original)")); g = q[q.model == "hpvc"].groupby("L").exact.min(); a.plot(g.index, 100 * g, label="HPVC", **sty("HPVC"))
    a.axvline(53, color="#999", lw=.7, ls="--"); a.text(90, 78, "$p$=53", fontsize=7, color="#555"); a.set(xscale="log", xlabel="Sequence length $L$", ylabel="Symbols recalled (%)"); a.legend(loc="center right")
    a = ax[3]; n = d[(d.kind == "noise") & (d.L == 16384)]
    for (m, b), c, k in zip(((4, 2), (8, 2), (16, 2), (4, 3)), ("#C8322B", "#E08A2E", "#8A62A8", "#3B6FB6"), "osv^"):
        g = n[(n.m == m) & (n.beta == b)].groupby("sigma")[["exact", "bound"]].mean(); a.plot(g.index, 100 * g.bound, color=c, lw=.9, ls="-" if b == 2 else "--"); a.plot(g.index, 100 * g.exact, k, color=c, mfc="none", ms=3, label=rf"$m$={m}, $\beta$={b}")
    a.set(xscale="log", xlabel=r"Weight noise $\sigma$", ylabel="Exact recall (%)", ylim=(-4, 165), yticks=(0, 50, 100)); a.legend(ncols=2, loc="upper center", handlelength=.8, columnspacing=.6, handletextpad=.3, fontsize=6.5); tag(ax); out(f, "main_theory")
def main_retrieval():
    f, ax = new(7.16, 2.45, 4, sharey=True); d = DF(J("e06")["rows"]); K = [k for k in K6 if k != "3-gram cosine"]
    for a, c, t in zip(ax, ("sub", "indel", "mixed"), "abc"): lines(a, d[d.channel == c], "e", "acc", K); a.set(xlabel="Error rate $e$")
    e = DF(J("e07")["rows"]); e["acc"] = e.k / e.n; lines(ax[3], e, "e", "acc", K + ["LSTM classifier", "Transformer classifier"]); ax[3].set(xlabel="Error rate $e$"); ax[0].set_ylabel("Correct retrieval (%)")
    for a, t in zip(ax, ("(a) Substitutions", "(b) Insertions, deletions", "(c) Mixed", "(d) Melodies")): a.set_title(t)
    leg(f, ax[3], 5); out(f, "main_retrieval")
def main_learning():
    f, ax = new(7.16, 2.75, 4); d = d11(); a = ax[0]; q = d.groupby(["method", "after", "seed"]).sym.mean().reset_index(); L = []
    for k in ("HPVC", "HTM", "LSTM", "LSTM + EWC", "LSTM + small replay", "Transformer + small replay", "Mamba"): g = q[q.method == k].groupby("after").sym; a.errorbar(g.mean().index + 1, 100 * g.mean(), 100 * ci(g), capsize=1.5, elinewidth=.6, label=k, **sty(k))
    a.set(xlabel="Tasks stored", ylabel="Recall, all stored tasks (%)", xticks=range(1, 6), ylim=(0, 105)); B = dict(loc="upper left", bbox_to_anchor=(-.32, -.27), fontsize=6.5, borderaxespad=0, handlelength=1.8); a.legend(**B)
    a = ax[1]; e = DF(J("e12")["rows"] + J("e12_htm"))
    for k in ("HPVC", "n-gram", "HTM", "LSTM", "Transformer", "Mamba"): g = e[e.method == k].groupby("n").acc; a.errorbar(g.mean().index, 100 * g.mean(), 100 * ci(g), capsize=1.5, elinewidth=.6, label=k, **sty(k))
    a.set(xscale="log", xlabel="Stored chorales", ylabel="Next-note accuracy (%)"); a.set_xticks([10, 30, 100, 222], ["10", "30", "100", "222"]); a.minorticks_off(); a.legend(**B)
    a = ax[2]; b = DF(J("e03")); b = b[b.kind == "bits"]
    for m, c, k in zip((4, 8, 12, 16), ("#C8322B", "#E08A2E", "#4B9B8E", "#3B6FB6"), "osD^"): g = b[b.m == m].groupby("bits").acc.mean(); a.plot(g.index, 100 * g, marker=k, color=c, label=f"$m$={m}"); a.axvline(m, color=c, lw=.6, ls=":")
    a.set(xlabel="Weight resolution (bits)", ylabel="Symbols recalled (%)", xticks=range(2, 19, 4)); a.legend(**B)
    a = ax[3]; t = DF(J("e13")); t = t[t.kind == "len"]
    for k in ("HPVC elastic", "HPVC aligned", "LCS, dynamic programming", "Edit distance (list)", "DTW"): g = t[t.method == k]; a.plot(g.L, g.us, label=k, **sty(k))
    a.set(xscale="log", yscale="log", xlabel="Sequence length $L$", ylabel="Time per pair (µs)"); a.legend(**B); tag(ax); out(f, "main_learning")
def e07_curves():
    f, a = new()
    for n in ("LSTM classifier", "Transformer classifier"):
        for i, t in enumerate(x for x in J("e07")["time"] if x["method"] == n): c = np.array(t["curve"]); a.plot(c[:, 0], 100 * c[:, 1], color=ST[n][0], ls=("-" if n[0] == "L" else "--"), lw=1, label=n if i == 0 else None)
    a.set(xlabel="Training step", ylabel="Held-out cues correct (%)", ylim=(0, 100)); a.legend(loc="lower right"); out(f, "e07_curves")
def e11_ewc():
    d = DF(J("e11_cl")["dev"]); f, a = new()
    for n in ("LSTM", "Transformer"): q = d[d.method == n]; a.plot(q.lam, 100 * q["all"], label=n, **sty(n)); a.plot(q.lam, 100 * q["last"], **(sty(n) | dict(ls=":", mfc="none")))
    a.set(xscale="log", xlabel=r"EWC penalty weight $\lambda$", ylabel="Recall (%)"); a.legend(); out(f, "e11_ewc")

def main_outlook():
    f, ax = new(7.16, 2.35, 4); r, g, b = "#C8322B", "#7A8B99", "#3B6FB6"
    a = ax[0]; d = J("e15"); q = DF(d["big"]); q = q[q.b <= 110]; a.plot(q.b, 100 * q.exact, color="#111", label="Flat column"); a.plot([4], [100 * d["hpvc4"]], "o", color=r, ms=5, label="HPVC, $m$=4")
    for x, t in ((11, "today"), (21, "+10 doublings")): a.axvline(x, color=g, lw=.8, ls="--"); a.text(x + 1.5, 88 if x == 11 else 76, t, fontsize=6.5, color="#444", bbox=dict(fc="white", ec="none", pad=.4))
    a.set(xlabel="Weight resolution (bits)", ylabel="Melodies recalled exactly (%)", ylim=(-3, 105), xlim=(0, 112)); a.legend(loc="lower right", fontsize=6.5)
    a = ax[1]; e = DF(J("e16")); m = e.groupby(["method", "steps"])[["recall", "unseen"]].mean().mul(100).reset_index()
    for k, c, mk, l in (("LSTM, blocks", "#5C9BD1", "*", "-"), ("LSTM, all data", "#274B73", "D", "--")):
        q = m[m.method == k].sort_values("steps"); a.plot(q.recall, q.unseen, color=c, marker=mk, ls=l, label=k)
        for j, z in enumerate(q.itertuples()):
            if j in (0, len(q) - 1): a.annotate(f"{z.steps}", (z.recall, z.unseen), xytext=(-3, 4) if j else (-4, -9), textcoords="offset points", fontsize=6, color="#555", ha="right" if j else "center")
    for k, c, mk in (("HPVC", r, "o"), ("HPVC + LSTM", "#7B1E5B", "s")): q = m[m.method == k]; a.plot(q.recall, q.unseen, mk, color=c, ms=5, label=k, ls="", zorder=6)
    a.set(xlabel="Stored notes recalled (%)", ylabel="Unseen notes predicted (%)", xlim=(5, 107), ylim=(36, 60)); a.legend(loc="lower right", fontsize=6.3, bbox_to_anchor=(1.02, -.02))
    T = 10 * 3600 * 16 * 365.25 * 80; z = J("e17"); t = DF(z["time"]); a = ax[2]; k = t.s.iloc[-1] / t.symbols.iloc[-1]; x = np.array([t.symbols.iloc[-1], T])
    a.plot(t.symbols, t.s, "o-", color=r, label="Measured"); a.plot(x, k * x, "--", color=r, label="Projected"); a.plot(x, k * x / 32, ":", color=b, label="Ten years later"); a.plot([T, T], [k * T / 32, k * T], "x", color="#333", ms=4); a.axhline(.1, color=g, lw=.8); a.text(1.1e4, .13, "0.1 s", fontsize=6.5, color="#444"); a.axvline(T, color=g, lw=.8, ls="--"); a.text(T * .75, 4e-5, "lifetime", fontsize=6.5, color="#444", rotation=90, ha="right", va="bottom")
    a.set(xscale="log", yscale="log", xlabel="Stored symbols", ylabel="Time per query (s)", ylim=(2e-5, 3e3)); a.set_xticks([1e4, 1e6, 1e8, 1e10]); a.legend(loc="upper left", fontsize=6.5)
    a = ax[3]; p = DF(z["pred"]); q = p.groupby("n").acc; sl, ic = np.polyfit(np.log10(p.n), p.acc, 1); a.errorbar(q.mean().index, 100 * q.mean(), 100 * ci(q), color=r, marker="o", capsize=1.5, elinewidth=.6, label="HPVC"); x = np.array([1e6, T]); a.plot(x, 100 * (ic + sl * np.log10(x)), "--", color=r, label="Projected"); a.plot([T], [100 * (ic + sl * np.log10(T))], "x", color="#333", ms=4); a.axvline(T, color=g, lw=.8, ls="--"); a.text(T * .75, 22, "lifetime", fontsize=6.5, color="#444", rotation=90, ha="right", va="bottom")
    a.set(xscale="log", xlabel="Stored characters", ylabel="Next character correct (%)", ylim=(20, 100)); a.set_xticks([1e3, 1e5, 1e7, 1e9]); a.legend(loc="upper left", fontsize=6.5)
    for a, s in zip(ax, "abcd"): a.set_title(f"({s})")
    out(f, "main_outlook")

if __name__ == "__main__":
    for n in sys.argv[1:] or ["schematic", "main_theory", "main_retrieval", "main_learning", "main_outlook", "e07_curves", "e11_ewc"] + [f"e{i:02d}" for i in range(1, 15)]: globals()[n]()
