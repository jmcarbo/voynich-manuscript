"""Reviewer check of the sheet effect (prior-1, prod-2, codex-4) and of the flat ratio (prior-3).

A  Whole-vocabulary match rate between leaves (no word selection) and glyph-bigram likeness with the
   40 commonest words removed; conjugate non-adjacent against neighbour leaves; quire-wise re-pairing
   of the NON-ADJACENT sheets only. Leave-one-word-out of the 15-word covariance.
B  Same 15-word covariance for readable texts poured (i) bound order, (ii) sheet by sheet,
   (iii) sheet by sheet with each sheet copied from a different work in the same language family.
C  phi_top / phi_mid of prior-3 for the same three pourings, plus leave-one-word-out for the manuscript.
   (iii) is a message whose exemplar changes by sheet: does it also give a flat ratio?
"""
import re
from collections import Counter, defaultdict

import numpy as np

from investigation.common import Line, natural_text, save, tokens, voynich, words, wrap
from investigation.r1_prior_sheet import leaves, score
from investigation.r1_prior_topics import STRATA, counts, phis


def leafno(x): return int(re.match(r"f(\d+)", x.page)[1])


def pairs(ids, meta):
    k = defaultdict(list)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if meta[i][0] == meta[j][0]:
                adj = ids[j] - ids[i] == 1; same = meta[i] == meta[j]
                k["conj" if same and not adj else "conj-adj" if same else "neigh" if adj else "quire"].append((i, j))
    return k


def simple(lines, mode):
    toks, meta = defaultdict(list), {}
    drop = {w for w, _ in Counter(words(lines)).most_common(40)} if mode == "glyph" else set()
    for x in lines:
        toks[leafno(x)] += [w for w in x.words if w not in drop]; meta[leafno(x)] = (x.meta["Q"], x.meta["B"])
    ids = sorted(k for k in toks if len(toks[k]) >= 40); U = []
    for i in ids:
        U.append(Counter(toks[i]) if mode == "word" else Counter(s[a:a + 2] for w in toks[i] for s in ["^" + w + "$"] for a in range(len(s) - 1)))
    keys = {k: i for i, k in enumerate(sorted(set().union(*U)))}; M = np.zeros((len(ids), len(keys)))
    for r, c in enumerate(U):
        for k, v in c.items(): M[r, keys[k]] = v
    tot = M.sum(0) / M.sum(); R = M / M.sum(1, keepdims=True)
    S = (R @ R.T) / (tot ** 2).sum() - 1 if mode == "word" else ((R - tot) / np.maximum(tot, 1e-4) ** .5) @ ((R - tot) / np.maximum(tot, 1e-4) ** .5).T
    return ids, [meta[i] for i in ids], S


def contrast(ids, meta, S, draws=20000):
    k = pairs(ids, meta); m = lambda t: round(float(np.mean([S[p] for p in k[t]])), 3) if k[t] else None
    g = defaultdict(list)
    for i, j in k["conj"]: g[meta[i][0]].append((i, j))
    rng = np.random.default_rng(0); null = np.zeros(draws); o = sum(S[p] for p in k["conj"])
    for v in g.values():
        a, b = np.array(v).T; null += S[a[None], b[np.argsort(rng.random((draws, len(b))), 1)]].sum(1)
    return dict(conj=m("conj"), neigh=m("neigh"), quire=m("quire"), conj_adj=m("conj-adj"), n=[len(k[t]) for t in ("conj", "neigh", "quire")], p_nonadjacent_only=round(float((1 + (null >= o - 1e-12).sum()) / (draws + 1)), 5))


def pour_sheets(streams, frame):
    """streams: list of token lists; sheet s takes the next words of streams[s % n]."""
    by = defaultdict(list)
    for x in frame: by[x.meta["Q"], x.meta["B"]].append(x)
    at = [0] * len(streams); out = []
    for s, ls in enumerate(by.values()):
        k = s % len(streams); r = wrap(streams[k][at[k]:], ls); at[k] += len(words(r)); out += r
    return out


def ratio(lines):
    c, _ = counts(lines); t, m = phis(c, [np.arange(15), np.arange(39, min(150, len(c)))]); return round(float(t), 3), round(float(m), 3), round(float(np.log2(max(m, 1e-3) / max(t, 1e-3))), 2)


if __name__ == "__main__":
    out = {}
    for ed in ("ZL", "IT"):
        for k, w in STRATA.items():
            L = voynich(ed, **w)
            for mode in ("word", "glyph"):
                out[f"A {ed} {k} {mode}"] = r = contrast(*simple(L, mode)); print(f"A {ed} {k} {mode}", r)
            ids, meta, cov = leaves(L, 0, 15); out[f"A {ed} {k} top15 nonadjacent"] = r = contrast(ids, meta, cov); print("   top15", r)
        L = voynich(ed, **STRATA["A1H"]); top = [w for w, _ in Counter(words(L)).most_common(15)]; res = {}
        for d in top:
            X = [Line(x.page, x.para, [v if v != d else "#" + str(i) + str(j) for j, v in enumerate(x.words)], x.start, x.end, x.meta) for i, x in enumerate(L)]
            r = contrast(*leaves(X, 0, 14), draws=2000); res[d] = (round(r["conj"] - r["neigh"], 3), r["p_nonadjacent_only"], ratio(X)[2])
        out[f"A {ed} leave-one-word-out (contrast, p, log2 ratio)"] = res; print("LOO", ed, res)
        for k, w in STRATA.items(): print("phi", ed, k, ratio(voynich(ed, **w)))
    T = {n: tokens(natural_text(n)) for n in ("la_vulgate_nt", "la_pliny", "la_apicius_recipes", "la_macer_herbal", "it_dante", "it_pittura", "it_artusi_recipes", "de_luther_nt", "de_herbarium", "en_culpeper_herbal", "ar_avicenna", "ar_quran", "tl_nt", "mi_nt", "tr_nt")}
    T["la_pliny"] = T["la_pliny"][8000:]
    mixes = {n: [T[n]] for n in T} | {"MIX latin 4 works": [T["la_vulgate_nt"], T["la_pliny"], T["la_apicius_recipes"], T["la_macer_herbal"]], "MIX latin prose 2": [T["la_vulgate_nt"], T["la_pliny"]], "MIX italian 3": [T["it_dante"], T["it_pittura"], T["it_artusi_recipes"]], "MIX german 2": [T["de_luther_nt"], T["de_herbarium"]], "MIX arabic 2": [T["ar_avicenna"], T["ar_quran"]]}
    for n, S in mixes.items():
        row = {}
        for k, w in STRATA.items():
            f = voynich(**w); L = pour_sheets(S, f); row[k + " phi"] = ratio(L)
            if k == "A1H": r = contrast(*leaves(L, 0, 15), draws=2000); row["sheet-poured A1H conj/neigh/quire/p"] = (r["conj"], r["neigh"], r["quire"], r["p_nonadjacent_only"])
        row["mean log2"] = round(float(np.mean([row[k + " phi"][2] for k in STRATA])), 2)
        out["B " + n] = row; print("B", n, row, flush=True)
    save("r1_review_stats_sheet", out)
