"""Layfield & Davis (2026): were the sheets loose, and can their order be recovered?

They report latent-semantic similarity of conjoint pages (1v|2r of one folded sheet) 0.433 against
facing pages 0.298, unlike two readable bound books, and propose orders for quires 13 and 20 that
raise facing similarity by 12% and 20%. Three checks they do not report.
 A  Hands are mixed by sheet, so facing pages often change hand and conjoint pages never do.
    Keep only pairs of equal hand, Currier variety and section, and swap partners inside those strata.
 B  If a sheet was written in reading order 1r 1v 2r 2v from one continuous source (N,K,C and
    also a single S stream), similarity falls with distance in that order: 1v|2r > 1r|2v.
    If a sheet is a batch (one sitting, one source sheet, one set of words in mind), all faces are
    alike. If a writer looks at the open surface (S), same-surface pairs 1v|2r and 2v|1r exceed 1r|2r, 1v|2v.
 C  Choosing the best of 120 or 720 orders always raises the score. How much is gained when lines are
    shuffled across the quire (no order to find), and how often is a KNOWN order recovered in readable texts?
Space as in the paper: 40-token chunks, tf-idf (df>=2), SVD k=75, cosine, mean over chunk pairs.
"""
import re
import numpy as np
from collections import defaultdict
from itertools import permutations
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from investigation.common import *

def pagewords(lines):
    d = defaultdict(list)
    for x in lines: d[x.page] += x.words
    return d
def chunks(ws):
    c = [ws[i:i + 40] for i in range(0, len(ws), 40)]
    if len(c) > 1 and len(c[-1]) < 20: c.pop()
    return [" ".join(x) for x in c]
class Space:
    def __init__(s, pages):
        docs = [c for w in pages.values() for c in chunks(w)]
        s.v = TfidfVectorizer(token_pattern=r"\S+", min_df=2).fit(docs); X = s.v.transform(docs)
        s.svd = TruncatedSVD(min(75, X.shape[1] - 1), random_state=0, n_iter=4).fit(X)
    def emb(s, ws):
        E = s.svd.transform(s.v.transform(chunks(ws))); return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)
def sim(a, b): return float((a @ b.T).mean())

META = {x.page: x.meta for x in voynich()}
def sheets():
    d = defaultdict(set)
    for p, m in META.items():
        if re.fullmatch(r"f\d+[rv]", p): d[m["Q"], m["B"]].add(int(p[1:-1]))
    full = {k: tuple(sorted(v)) for k, v in d.items() if len(v) == 2 and all(f"f{i}{s}" in META for i in v for s in "rv")}
    return full
SH = sheets()
tag = lambda p: tuple(META[p].get(k) for k in "LHI")
PAIRS = {"confol": [("1r", "1v"), ("2r", "2v")], "inner_1v2r": [("1v", "2r")], "outer_1r2v": [("1r", "2v")], "diag_rr": [("1r", "2r")], "diag_vv": [("1v", "2v")]}

def profile(pages, rng, boot=0):
    """each within-sheet pair type minus the mean of the same faces taken from different sheets of the same stratum"""
    S = Space(pages); E = {p: S.emb(w) for p, w in pages.items() if len(w) >= 20}
    st = defaultdict(list)
    for k, (a, b) in SH.items():
        f = {f"{i}{s}": f"f{l}{s}" for i, l in ((1, a), (2, b)) for s in "rv"}
        if all(p in E for p in f.values()) and len({tag(p) for p in f.values()}) == 1: st[(k[0], *tag(f["1r"]))].append(f)
    st = {k: v for k, v in st.items() if len(v) > 1}; rows = []
    for v in st.values():
        for i, f in enumerate(v):
            r = {}
            for n, ps in PAIRS.items():
                own = np.mean([sim(E[f[x]], E[f[y]]) for x, y in ps]); oth = np.mean([sim(E[f[x]], E[g[y]]) for x, y in ps for j, g in enumerate(v) if j != i] + [sim(E[g[x]], E[f[y]]) for x, y in ps for j, g in enumerate(v) if j != i])
                r[n] = own - oth
            rows.append(list(r.values()))
    R = np.array(rows); m = R.mean(0); out = {n: round(float(x), 3) for n, x in zip(PAIRS, m)}
    out["inner_minus_outer"] = round(float(m[1] - m[2]), 3); out["surface_minus_diag"] = round(float((m[1] + m[2] - m[3] - m[4]) / 2), 3); out["sheets"] = len(R)
    if boot:
        B = np.array([R[rng.integers(len(R), size=len(R))].mean(0) for _ in range(boot)]); q = lambda x: [round(float(v), 3) for v in np.percentile(x, [2.5, 97.5])]
        out["ci"] = {n: q(B[:, i]) for i, n in enumerate(PAIRS)} | {"inner_minus_outer": q(B[:, 1] - B[:, 2]), "surface_minus_diag": q((B[:, 1] + B[:, 2] - B[:, 3] - B[:, 4]) / 2)}
    # raw replication and the hand confound
    fac, con = [], []
    for k, (a, b) in SH.items():
        x, y = f"f{a}v", f"f{b}r"
        if x in E and y in E: con.append((sim(E[x], E[y]), 1))
    pg = [p for p in dict.fromkeys(META) if re.fullmatch(r"f\d+[rv]", p)]
    for p in pg:
        if p[-1] != "v": continue
        q = f"f{int(p[1:-1]) + 1}r"
        if p in E and q in E and META[p]["Q"] == META[q]["Q"] and (int(p[1:-1]), int(q[1:-1])) not in SH.values(): fac.append((sim(E[p], E[q]), tag(p) == tag(q)))
    f = lambda v: [round(float(np.mean(v)), 3), len(v)] if len(v) else None
    out["raw"] = dict(conjoint=f([s for s, _ in con]), facing=f([s for s, _ in fac]), facing_same_tag=f([s for s, t in fac if t]), facing_other_tag=f([s for s, t in fac if not t]))
    return out

def singulion_order():
    """page order if each sheet is read 1r 1v 2r 2v, sheets in catalogue order"""
    o = []
    for k, (a, b) in SH.items(): o += [f"f{a}r", f"f{a}v", f"f{b}r", f"f{b}v"]
    return o
def pour(ws, order, size):
    d, i = {}, 0
    for p in order:
        n = size[p]
        if i + n > len(ws): break
        d[p] = ws[i:i + n]; i += n
    return d

def order_test(pages, S, q, rng, nulls=0, lines=None):
    k = [v for key, v in SH.items() if key[0] == q]; P = list(permutations(range(len(k)))); P = np.array(P)
    if any(f"f{a}r" not in pages or f"f{b}v" not in pages for a, b in k): return None
    def table(pg): return np.array([[sim(S.emb(pg[f"f{x[1]}v"]), S.emb(pg[f"f{y[0]}r"])) if x != y else 0 for y in k] for x in k])
    def score(M): return M[P[:, :-1], P[:, 1:]].mean(1)
    s = score(table(pages)); o = dict(best_over_mean=round(float(s.max() / s.mean() - 1), 3), second_over_mean=round(float(np.sort(s)[-2] / s.mean() - 1), 3), given_order_percentile=round(float((s < s[0]).mean() + ((s == s[0]).mean()) / 2), 3), given_order_is_best=bool(s.argmax() == 0), best=[f"{k[i][0]}|{k[i][1]}" for i in P[s.argmax()]])
    if nulls:
        pp = [p for a, b in k for p in (f"f{a}r", f"f{a}v", f"f{b}r", f"f{b}v")]; L = [ln for p in pp for ln in lines[p]]; g = []
        for _ in range(nulls):
            fl = [w for i in rng.permutation(len(L)) for w in L[i]]; d = pour(fl, pp, {p: len(pages[p]) for p in pp}); t = score(table(d)); g.append(t.max() / t.mean() - 1)
        o["null_gain"] = [round(float(x), 3) for x in (np.mean(g), *np.percentile(g, [2.5, 97.5]))]; o["p"] = round(float((1 + sum(x >= s.max() / s.mean() - 1 for x in g)) / (1 + nulls)), 3)
    return o

def main():
    out = {}; size = {p: len(w) for p, w in pagewords(voynich()).items()}
    for ed in ("ZL", "IT"):
        rng = np.random.default_rng(4); pg = pagewords(voynich(ed)); r = profile(pg, rng, 1000); ln = defaultdict(list)
        for x in voynich(ed): ln[x.page].append(x.words)
        S = Space(pg); r["orders"] = {q: order_test(pg, S, q, rng, 300, ln) for q in ("M", "T")}; out[ed] = r; print(ed, json.dumps(r))
    C = {}; od = singulion_order(); sz = {p: size.get(p, 0) for p in od}; od = [p for p in od if sz[p]]
    for n in [*natural_names(), "naibbe_pliny", "timm"]:
        ws = words(natural(n) if n in natural_names() else generated(n))
        d = pour(ws, od, sz)
        if len(d) < 60: continue
        rng = np.random.default_rng(4); e = {p: 0 for p in d}
        try: r = profile(d, rng); S = Space(d); r["orders"] = {q: order_test(d, S, q, rng) for q in ("M", "T")}
        except Exception as x: print(n, repr(x)); continue
        r.pop("raw"); C[n] = r; print(n, json.dumps(r))
    out["poured_as_loose_sheets"] = C; N = [v for k, v in C.items() if k in natural_names()]
    out["summary_natural_loose"] = dict(texts=len(N), **{k: [round(float(np.mean([v[k] for v in N])), 3), round(float(np.std([v[k] for v in N])), 3)] for k in [*PAIRS, "inner_minus_outer", "surface_minus_diag"]},
        **{f"order_{q}": dict(exact=int(sum(bool(v["orders"][q]) and v["orders"][q]["given_order_is_best"] for v in N)), n=int(sum(bool(v["orders"][q]) for v in N)), mean_percentile=round(float(np.mean([v["orders"][q]["given_order_percentile"] for v in N if v["orders"][q]])), 3), mean_gain=round(float(np.mean([v["orders"][q]["best_over_mean"] for v in N if v["orders"][q]])), 3)) for q in ("M", "T")})
    print(json.dumps(out["summary_natural_loose"])); save("r1_codex_sheets", out)
main()
