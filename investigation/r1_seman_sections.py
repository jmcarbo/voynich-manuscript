"""Subject or scribe/drift? Two natural experiments on section vocabulary.

E1 (hand 1, Currier A only). Ten herbal pages (f87, f90, f93, f96) sit in quires O and Q
   among/near the pharma pages (quires O, S), far from the main Herbal A run (A-G).
   Score each page on the axis main-herbal (0) .. pharma (1).
   N,K: subject decides, so ~0. S/G drift in time or place: well above 0, ~1 at the limit.
   C: like N if the cipher preserves words, no axis at all if homophonic.
E2 (Currier B). Herbal pages by hands 2, 3 and 5, balneological pages by hand 2, stars by hand 3.
   N,K: herbal sheets by hands 3 and 5 are nearest to the herbal of hand 2.
   S/G by individual scribes or by place: nearest to the same hand or the neighbouring quire.
D2 is an unbiased squared distance between word distributions (products only between
different sheets), in the chi-square metric. Line-first, line-last and paragraph-first-line
words can be dropped so that layout cannot carry the effect.
Real-text controls: Culpeper, herb entries versus his dispensatory chapters; Artusi early
versus late recipes. No-message controls: timm, v12, v13 on the same pages.
"""
from collections import Counter, OrderedDict

import numpy as np

from investigation.common import *
from investigation.common import _generated

rng = np.random.default_rng(2)


def matrix(lines, inner):
    pg = OrderedDict()
    for x in lines:
        if inner and x.start: continue
        ws = x.words[1:-1] if inner else x.words
        pg.setdefault(x.page, (x.meta, []))[1].extend(ws)
    pg = {p: v for p, v in pg.items() if len(v[1]) >= 15}
    f = Counter(w for _, ws in pg.values() for w in ws)
    vocab = {w: i for i, w in enumerate(w for w in f if f[w] >= 5)}
    X = np.zeros((len(pg), len(vocab)))
    for r, (_, ws) in enumerate(pg.values()):
        for w in ws:
            if w in vocab: X[r, vocab[w]] += 1
    n = np.array([len(ws) for _, ws in pg.values()], float)
    sheet = np.array([v[0].get("Q", "?") + v[0].get("B", "?") for v in pg.values()])
    return list(pg), X, n, sheet


def cross(X, n, sheet, a, b, W):
    """unbiased sum_w p_a p_b W, page pairs on different sheets only"""
    A, B = X[a] * np.sqrt(W), X[b] * np.sqrt(W)
    K = A @ B.T; ok = sheet[a][:, None] != sheet[b][None]
    return float((K * ok).sum() / (np.outer(n[a], n[b]) * ok).sum())


def d2(X, n, s, a, b, W):
    return cross(X, n, s, a, a, W) + cross(X, n, s, b, b, W) - 2 * cross(X, n, s, a, b, W)


def metric(X, n, groups):
    p = np.mean([(X[g].sum(0) + .5) / n[g].sum() for g in groups], 0)
    return 1 / p


def axis(lines, main, near, far, test, inner, boot=300):
    """position of test pages between main (0) and far (1); near reported too"""
    names, X, n, s = matrix(lines, inner); ix = {p: i for i, p in enumerate(names)}
    G = [np.array([ix[p] for p in g if p in ix]) for g in (main, far, test)]
    W = metric(X, n, G[:2])
    def pos(m, f, t):
        c = lambda a, b: cross(X, n, s, a, b, W)
        # projection of (t-m) on (f-m), unbiased products between sheets
        return (c(t, f) - c(t, m) - c(m, f) + c(m, m)) / d2(X, n, s, m, f, W)
    est = float(pos(*G)); bs = []
    for _ in range(boot):
        r = []
        for g in G:
            sh = sorted(set(s[g])); pick = rng.choice(len(sh), len(sh)); 
            if len(sh) > 1:
                while len(set(pick)) < 2: pick = rng.choice(len(sh), len(sh))
            r.append(np.concatenate([g[s[g] == sh[k]] for k in pick]))
        bs.append(pos(*r))
    return dict(position=round(est, 2), ci=np.percentile(bs, [2.5, 97.5]).round(2).tolist(),
                D2_main_far=round(float(d2(X, n, s, G[0], G[1], W)), 2), pages=[len(g) for g in G])


def sets():
    A = OrderedDict((x.page, x.meta) for x in voynich("ZL", L="A", H="1"))
    H = [p for p, m in A.items() if m["I"] == "H"]
    return dict(main=[p for p in H if A[p]["Q"] in "ABCDE"], fg=[p for p in H if A[p]["Q"] in "FG"],
                late=[p for p in H if A[p]["Q"] in "OQ"], pharma=[p for p, m in A.items() if m["I"] == "P"])


def nearest(lines, inner):
    """E2: each Currier B sheet against section profiles built from OTHER sheets. Values are squared
    distance to each profile minus the sheet's own (unknowable) norm; the smallest wins."""
    lines = [x for x in lines if x.meta.get("L") == "B"]
    names, X, n, s = matrix(lines, inner); M = {x.page: x.meta for x in lines}
    lab = np.array([{"H": "Herbal", "B": "Bio", "S": "Stars"}.get(M[p]["I"], "-") + M[p].get("H", "?") for p in names])
    prof = {"Herbal(hand2)": "Herbal2", "Bio(hand2)": "Bio2", "Stars(hand3)": "Stars3"}
    W = metric(X, n, [np.where(lab == v)[0] for v in prof.values()]); out = {}
    for sh in dict.fromkeys(s):
        for L in dict.fromkeys(lab[s == sh]):
            t = np.where((s == sh) & (lab == L))[0]; d = {}
            for k, v in prof.items():
                b = np.where((lab == v) & (s != sh))[0]
                if len(set(s[b])) > 1: d[k] = round(cross(X, n, s, b, b, W) - 2 * cross(X, n, s, t, b, W), 2)
            m = min(d.values()); out[f"{L} sheet {sh} {names[t[0]]}"] = {k: round(v - m, 2) for k, v in d.items()} | {"tokens": int(n[t].sum())}
    return out


def rank_test(d):
    """exact: are the four late herbal sheets drawn from the main-run sheets?"""
    from itertools import combinations
    late = [d[k]["closer_to_pharmaS_than_main"] for k in ("f87", "f90", "f93", "f96")]; a = np.array(late + d["placebo_main_sheets_closer_to_pharmaS"]); r = a.argsort().argsort()
    o = r[:4].sum(); c = [sum(x) for x in combinations(range(len(a)), 4)]; return float(np.mean([x >= o for x in c]))


def natural_sections():
    """Culpeper: herb entries on herbal pages, dispensatory on pharma pages. Same geometry."""
    S = sets(); V = voynich("ZL", L="A", H="1")
    t = natural_text("en_culpeper_herbal"); k = t.find("DIRECTIONS FOR MAKING SYRUPS"); k = t.find("DIRECTIONS FOR MAKING SYRUPS", k + 100) if k < len(t) / 4 else k
    herb, disp = tokens(t[len(t) // 20:k]), tokens(t[k:])
    fh = [x for x in V if x.page in S["main"] + S["fg"] + S["late"]]; fp = [x for x in V if x.page in S["pharma"]]
    # spread the herb pages through the whole herbal: late pages come from 60% on
    e = [x for x in fh if x.page not in S["late"]]; l = [x for x in fh if x.page in S["late"]]
    cul = wrap(herb, e) + wrap(herb[int(.6 * len(herb)):], l) + wrap(disp, fp)
    a = tokens(natural_text("it_artusi_recipes")); art = wrap(a[5000:], e) + wrap(a[int(.6 * len(a)):], l) + wrap(a[int(.85 * len(a)):], fp)
    return {"MSG culpeper herbs vs dispensatory": cul, "MSG artusi early vs late recipes": art}


def direct(lines, inner):
    """distances of each late herbal sheet to the main herbal and to pharma in ANOTHER quire"""
    S = sets(); M = {x.page: x.meta for x in lines}
    names, X, n, s = matrix(lines, inner); ix = {p: i for i, p in enumerate(names)}
    g = lambda ps: np.array([ix[p] for p in ps if p in ix])
    main, pS = g(S["main"]), g([p for p in S["pharma"] if M[p]["Q"] == "S"])
    pO = g([p for p in S["pharma"] if M[p]["Q"] == "O"])
    W = metric(X, n, [main, g(S["pharma"])]); out = {}
    def mixed(a, b):  # closeness of a to b, less b's own coherence; no within-a product needed
        return cross(X, n, s, b, b, W) - 2 * cross(X, n, s, a, b, W)
    for sh in ("f87", "f90", "f93", "f96"):
        t = g([p for p in S["late"] if p.startswith(sh)])
        out[sh] = {"closer_to_pharmaS_than_main": round(mixed(t, main) - mixed(t, pS), 2),
                   "scale D2(main,pharmaS)": round(d2(X, n, s, main, pS, W), 2), "tokens": int(n[t].sum())}
    t = g(S["late"])
    out["D2"] = {"late-main": round(d2(X, n, s, t, main, W), 2), "late-pharmaS": round(d2(X, n, s, t, pS, W), 2),
                 "late-pharmaO": round(d2(X, n, s, t, pO, W), 2), "main-pharmaS": round(d2(X, n, s, main, pS, W), 2),
                 "pharmaO-pharmaS": round(d2(X, n, s, pO, pS, W), 2)}
    # every single main-run herbal sheet as a placebo for the late sheets
    pl = []
    for q in sorted(set(s[g(S["main"] + S["fg"])])):
        a = np.array([i for i in g(S["main"] + S["fg"]) if s[i] == q]); m = np.array([i for i in main if s[i] != q])
        pl.append(round(mixed(a, m) - mixed(a, pS), 2))
    out["placebo_main_sheets_closer_to_pharmaS"] = pl
    return out


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["E1"]:
        S = sets(); res = {"n": {k: len(v) for k, v in S.items()}}
        A = {f"{ed} manuscript": voynich(ed, L="A", H="1") for ed in ("ZL", "IT")} | natural_sections()
        for g in ("v12", "v13"): A["NONE " + g] = [x for x in generated(g) if x.meta.get("L") == "A" and x.meta.get("H") == "1"]
        V = voynich("ZL", L="A", H="1")  # pour in reading order: timm is only just long enough
        A["NONE timm"] = wrap(_generated("timm").split(), V)
        A["MSG naibbe_pliny"] = wrap(_generated("naibbe_pliny").split(), V)
        A["MSG la_pliny one book, drift only"] = wrap(tokens(natural_text("la_pliny")), V)
        for k, L in A.items():
            for inner in (False, True):
                res[f"E1 {k} inner={inner}"] = {t: axis(L, S["main"], None, S["pharma"], S[t], inner, 150) for t in ("fg", "late")}
                if "manuscript" in k or "culpeper" in k: res[f"E1 sheets {k} inner={inner}"] = r = direct(L, inner); r["exact_rank_p"] = rank_test(r); print(k, inner, r["D2"], "p", r["exact_rank_p"])
        save("r1_seman_sections_E1", res)
    else:
        res = {}
        B = {f"{ed} manuscript": voynich(ed) for ed in ("ZL", "IT")} | {g: generated(g) for g in ("v12", "v13", "naibbe_pliny")} | {"la_pliny": natural("la_pliny"), "en_culpeper": natural("en_culpeper_herbal")}
        for k, L in B.items():
            for inner in (False, True):
                res[f"E2 {k} inner={inner}"] = r = nearest(L, inner)
                hit = lambda w: [f"{sum(1 for a, b in r.items() if a.startswith(w) and b.get(v) == 0)}/{sum(1 for a in r if a.startswith(w))}" for v in ("Herbal(hand2)", "Bio(hand2)", "Stars(hand3)")]
                print("E2", k, inner, "nearest profile Herbal2/Bio2/Stars3:", {w: hit(w) for w in ("Herbal2", "Herbal3", "Herbal5", "Bio2", "Stars3", "-")})
                if "manuscript" in k: print("\n".join(f"      {a} {b}" for a, b in r.items() if not a.startswith(("Bio", "Stars"))))
        save("r1_seman_sections_E2", res)
