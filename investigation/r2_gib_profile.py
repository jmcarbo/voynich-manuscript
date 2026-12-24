"""Do people improvising meaningless text show the manuscript's signature properties?

Every text has a volunteer's size (100-480 words) and line structure (r2_gib_corpora). Fourteen properties,
each measured inside one text against chance for THAT text, then averaged; the unit is the volunteer, the
natural-language source, or the manuscript text. Additive measures (excess over chance, own standard error)
get a random-effects mean and a spread between persons; count ratios (observed / expected) a gamma-Poisson one.

 like1     likeness (1 - edits/longer length) of neighbours in a line, minus the mean for word pairs of the same
           two lengths in the text, identical words left out; points
 near1     neighbours exactly one edit apart / expected from the same two lengths
 like23    the same as like1 for words 2-3 places apart inside a line;  like23x: 2-3 apart but across a line break
 rep1      word repeated at once / expected from the text's own word counts;  rep23 same at 2-3 places
 junc      information between last letter and next first letter, over shuffles that keep place in line; mbit
 juncbrk   the same across the line break
 start,end information between 'first (last) word of the line' and its first (last) letter, over shuffles; mbit
 pairs     repeated exact word pairs / shuffles keeping place in line;  pairsE  same, keeping first+last letter too
 rare      words used exactly twice: both uses within 50 words / chance
 top, mid  clumping by quarter of the text of the 5 commonest words and of the other words used 3+ times
 lenac     correlation of neighbouring word lengths inside a line

PREDICTIONS (before computing; known already from round 1 with other statistics: volunteers' rep1 about .6, no
excess of neighbours within one edit, rare pairs 1.3x)
 N message, plain language: like1 < 0, rep1 << 1, pairs > 1 and pairsE > 1, rare high, top < mid, start/end about 0
   in prose, junc small, like23 about 0.
 S/G self-citation as claimed by Timm & Schinner and by the volunteers' own reports: like1 > 0, near1 > 1,
   rep1 >= 1, pairs about 1, like23 > 0.
 C/T a trained rule system: junc large, start/end large, pairsE about 1; people without a rule: junc small.
DECISION RULE per property. NAT = central 95% of natural sources. PERSON = range holding 90% of volunteers after
sampling noise is removed. V = manuscript, held-out half of the sheets.
   outside NAT, inside PERSON  -> typical of improvisation (supports it)
   inside NAT, outside PERSON  -> typical of meaning
   outside both                -> neither explains it: needs a system or a habit volunteers do not show
   inside both                 -> says nothing at this length
Also reported: volunteers' mean with interval, so 'improvisers do this on average' is not confused with 'someone
might'. 16 numbers per corpus, 13 scored (like23x, juncbrk and near1 are supporting).
"""
import sys
import warnings

import numpy as np
from scipy.stats import gamma

from investigation import r2_gib_corpora as C
from investigation.common import generated, save, words
from investigation.r1_prod_vertical import edit

warnings.filterwarnings("ignore")
ADD = ["like1", "like23", "like23x", "junc", "juncbrk", "start", "end", "lenac"]
CNT = ["near1", "rep1", "rep23", "pairs", "pairsE", "rare", "top", "mid"]


def mi(a, b, ka, kb):
    t = np.bincount(a * kb + b, minlength=ka * kb).reshape(ka, kb).astype(float); n = t.sum()
    if n == 0: return 0.0
    e = np.outer(t.sum(1), t.sum(0)) / n; m = t > 0
    return 1000 * float((t[m] * np.log2(t[m] / e[m])).sum() / n)


def text_stats(lines, rng, B=40):
    ws = [w for l in lines for w in l]; N = len(ws); n = np.array([len(l) for l in lines])
    line = np.repeat(np.arange(len(n)), n); pos = np.concatenate([np.arange(k) for k in n]); L = n[line]
    cls = np.where(L == 1, 3, np.where(pos == 0, 0, np.where(pos == L - 1, 2, 1)))
    types, t = np.unique(ws, return_inverse=True); types = types.tolist(); V = len(types); cnt = np.bincount(t).astype(float)
    ln = np.array([len(w) for w in types]); i, j = np.triu_indices(V, 1); short = [w[:15] for w in types]
    d = edit([short[a] for a in i], [short[b] for b in j]); s = 1 - d / np.maximum(np.minimum(ln[i], 15), np.minimum(ln[j], 15))
    S = np.zeros((V, V)); S[i, j] = S[j, i] = s; near = np.zeros((V, V), bool); near[i, j] = near[j, i] = d == 1
    cap = np.minimum(ln, 12); cell = np.minimum.outer(cap, cap) * 13 + np.maximum.outer(cap, cap)
    W = np.outer(cnt, cnt); np.fill_diagonal(W, 0); q = cell.ravel(); den = np.maximum(np.bincount(q, W.ravel(), 170), 1e-9)
    ES = (np.bincount(q, (W * S).ravel(), 170) / den)[cell]; EN = (np.bincount(q, (W * near).ravel(), 170) / den)[cell]
    same = (cnt * (cnt - 1)).sum() / (N * (N - 1)); at = np.arange(N); out = {}
    def lag(ks, across=False):
        a = np.concatenate([at[:N - k] for k in ks]); b = np.concatenate([at[k:] for k in ks]); m = (line[b] - line[a] == 1) if across else line[a] == line[b]
        return a[m], b[m]
    def like(a, b):
        x, y = t[a], t[b]; m = x != y; r = 100 * (S[x[m], y[m]] - ES[x[m], y[m]])
        return (r.mean(), r.std(ddof=1) / np.sqrt(len(r))) if len(r) > 5 else (np.nan, np.nan)
    a1, b1 = lag([1]); a2, b2 = lag([2, 3]); x1, y1 = t[a1], t[b1]
    out["like1"] = like(a1, b1); out["like23"] = like(a2, b2); out["like23x"] = like(*lag([2, 3], True))
    m = x1 != y1; out["near1"] = (near[x1[m], y1[m]].sum(), EN[x1[m], y1[m]].sum())
    out["rep1"] = ((x1 == y1).sum(), len(a1) * same); out["rep23"] = ((t[a2] == t[b2]).sum(), len(a2) * same)
    chars = sorted(set("".join(types))); K = len(chars); ix = {c: k for k, c in enumerate(chars)}
    fg, lg = np.array([ix[w[0]] for w in types]), np.array([ix[w[-1]] for w in types])
    def perm(g):
        p = np.empty(N, int); p[np.argsort(g, kind="stable")] = np.lexsort((rng.random(N), g)); return t[p]
    def junc(u):
        x, y = u[a1], u[b1]; m = x != y; return mi(lg[x[m]], fg[y[m]], K, K)
    def bi(u):
        x, y = u[a1], u[b1]; m = x != y; c = np.unique(x[m].astype(np.int64) * V + y[m], return_counts=True)[1]; return (c * (c - 1) / 2).sum()
    nullj, nullp, nulle, nulls, nullf = [], [], [], [], []; edges = fg[t] * K + lg[t]; first, last = (pos == 0).astype(int), (pos == L - 1).astype(int)
    zero = np.zeros(N, int)
    for _ in range(B):
        u = perm(cls); nullj.append(junc(u)); nullp.append(bi(u)); nulle.append(bi(perm(edges))); v = perm(zero)
        nulls.append(mi(first, fg[v], 2, K)); nullf.append(mi(last, lg[v], 2, K))
    z = lambda o, e: (o - np.mean(e), max(np.std(e, ddof=1), 1e-6))
    out["junc"] = z(junc(t), nullj); out["start"] = z(mi(first, fg[t], 2, K), nulls); out["end"] = z(mi(last, lg[t], 2, K), nullf)
    out["pairs"] = (bi(t), np.mean(nullp)); out["pairsE"] = (bi(t), np.mean(nulle))
    e = np.cumsum(n) - 1; l, f = lg[t[e[:-1]]], fg[t[e[:-1] + 1]]; out["juncbrk"] = z(mi(l, f, K, K), [mi(l, rng.permutation(f), K, K) for _ in range(B)])
    where = [np.flatnonzero(t == k) for k in np.flatnonzero(cnt == 2)]; g = min(50, N - 1); chance = 1 - (N - g) * (N - g - 1) / (N * (N - 1))
    out["rare"] = (sum(w[1] - w[0] <= g for w in where), len(where) * chance)
    quarter = at * 4 // N; Q = np.zeros((V, 4)); np.add.at(Q, (t, quarter), 1); m = np.bincount(quarter); p = (m * (m - 1)).sum() / (N * (N - 1))
    o = (Q * (Q - 1)).sum(1) / 2; ee = cnt * (cnt - 1) / 2 * p; order = np.argsort(-cnt, kind="stable"); top = order[:5]; mid = np.array([k for k in order[5:] if cnt[k] >= 3], int)
    out["top"] = (o[top].sum(), ee[top].sum()); out["mid"] = (o[mid].sum(), ee[mid].sum())
    zl = np.array([len(w) for w in ws], float); zl = (zl - zl.mean()) / zl.std(); out["lenac"] = (float((zl[a1] * zl[b1]).mean() + 1 / (N - 1)), 1 / np.sqrt(len(a1)))
    return out


def measure(texts, seed=1, B=40):
    rng = np.random.default_rng(seed); rows = [text_stats(x, rng, B) for x in texts]
    return {k: np.array([r[k] for r in rows], float) for k in ADD + CNT}


def value(k, x, w=None):
    """One number for a group of texts."""
    x = x[~np.isnan(x).any(1)]
    if k in CNT: return float(x[:, 0].sum() / x[:, 1].sum()) if x[:, 1].sum() > 0 else np.nan
    v = 1 / x[:, 1] ** 2 if k != "junc" else np.ones(len(x)); return float((x[:, 0] * v).sum() / v.sum())


def boot(k, x, seed=3, n=1000):
    rng = np.random.default_rng(seed); x = x[~np.isnan(x).any(1)]
    return np.nanpercentile([value(k, x[rng.integers(0, len(x), len(x))]) for _ in range(n)], [2.5, 97.5]).round(3).tolist()


def persons(k, x):
    """Mean over persons and the range that holds 90% of persons, sampling noise removed."""
    x = x[~np.isnan(x).any(1)]
    if k in ADD:
        y, v = x[:, 0], x[:, 1] ** 2; w = 1 / v; m = (w * y).sum() / w.sum(); Qs = (w * (y - m) ** 2).sum(); c = w.sum() - (w ** 2).sum() / w.sum()
        tau2 = max(0.0, (Qs - (len(y) - 1)) / c); w = 1 / (v + tau2); m = (w * y).sum() / w.sum(); sd = np.sqrt(tau2 + 1 / w.sum())
        return float(m), float(np.sqrt(tau2)), [float(m - 1.645 * sd), float(m + 1.645 * sd)]
    o, e = x[:, 0], x[:, 1]; m = o.sum() / e.sum(); v = max(((o - m * e) ** 2).sum() - m * e.sum(), 0) / (e ** 2).sum(); v = max(v, 1e-4)
    return float(m), float(np.sqrt(v)), [float(gamma.ppf(p, m * m / v, scale=v / m)) for p in (.05, .95)]


def main(which):
    res = {}
    if which == "controls":
        vol = measure(list(C.volunteers().values()), B=200); ks = list(C.volunteers())
        res["volunteers"] = {k: dict(value=value(k, vol[k]), ci=boot(k, vol[k]), person=persons(k, vol[k]), each=dict(zip(ks, vol[k].round(3).tolist()))) for k in ADD + CNT}
        res["natural"] = {}
        for n in C.prose_names(): 
            tx = C.prose(n, 16)
            if len(tx) >= 4: m = measure(tx); res["natural"][n] = {k: value(k, m[k]) for k in ADD + CNT}
        res["verse"] = {n: {k: value(k, v) for k, v in measure(C.verse(n)).items()} for n in ("it_dante", "fi_kalevala", "la_macer_herbal")}
    else:
        from investigation.r1_prod_vertical import timm_native
        from investigation.r1_review_meaning_wordpick import wordpick
        from investigation.common import natural_text
        def many(tx, B=40): m = measure(tx, B=B); return {k: dict(value=value(k, m[k]), ci=boot(k, m[k]), n=len(tx)) for k in ADD + CNT}
        flat = lambda d: [t for v in d.values() for t in v]
        if which == "manuscript":
            for h, tag in ((0, "tune"), (1, "held")):
                for ed in ("ZL", "IT"):
                    d = C.manuscript(ed, h); res[f"{ed}_{tag}"] = many(flat(d))
                    if ed == "ZL":
                        for s, tx in d.items():
                            if len(tx) >= 6: res[f"{ed}_{tag}_{s}"] = many(tx)
        else:
            res["v12"], res["v13"] = [many(flat(C.manuscript(lines=generated(g)))[:60]) for g in ("v12", "v13")]
            res["timm"] = many(C.cut_lines([x.words for x in timm_native()])); res["naibbe"] = many(C.pour(words(generated("naibbe_pliny"))))
            E3, _ = wordpick(natural_text("la_pliny"), True); res["edgecipher"] = many(flat(C.manuscript(lines=E3))[:60])
            lo = C.loagaeth(); g = C.loagaeth_grid(); mars, fr = C.martian()
            res["loagaeth_1a"], res["loagaeth_1b"] = [many(C.pour([w for r in lo[x] for w in r]), 200) for x in ("LEAF 1a", "LEAF 1b")]
            res["loagaeth_grid"] = many([v for v in g.values()], 200)
            res["martian"], res["martian_french"] = many(C.cut_lines(mars), 200), many(C.cut_lines(fr), 200)
    save(f"r2_gib_profile_{which}", res); show(which, res)


def show(which, res):
    f = lambda x: f"{x:7.2f}"
    if which == "controls":
        N = {k: np.array([r[k] for r in res["natural"].values()]) for k in ADD + CNT}; print("natural sources", len(res["natural"]))
        for k in ADD + CNT:
            v = res["volunteers"][k]; q = np.nanpercentile(N[k], [2.5, 50, 97.5])
            print(f"{k:8s} volunteers {v['value']:7.2f} {v['ci']} persons mean {v['person'][0]:6.2f} sd {v['person'][1]:5.2f} 90% [{v['person'][2][0]:.2f},{v['person'][2][1]:.2f}] | natural {q.round(2).tolist()} share above volunteers {np.mean(N[k] > v['value']):.2f} | verse", [round(r[k], 2) for r in res["verse"].values()])
    else:
        print(" " * 22 + " ".join(f"{k:>7s}" for k in ADD + CNT))
        for n, r in res.items(): print(f"{n:22s}" + " ".join(f(r[k]["value"]) for k in ADD + CNT), r["like1"]["n"])
    sys.stdout.flush()


if __name__ == "__main__":
    main(sys.argv[1])
