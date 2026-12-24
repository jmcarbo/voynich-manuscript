"""Does the topic change when the page changes? Exact and near word recurrence across
page (or entry) boundaries at MATCHED token distance.

Predictions
 N  one plant per page: exact repeats jump up inside a page relative to an equally
    distant pair straddling a page boundary; near-forms (edit distance 1) jump less,
    since topic words are unrelated in form (inflection adds some).
 K  as N. C (homophonic/verbose, e.g. Naibbe): the jump is blurred towards 1.
 S  repeats decay with distance. A jump occurs only if the source page is out of
    sight, and near-forms jump as much as exact forms.
 T,G no jump, unless tables/mood change by page.
Statistic: Mantel-Haenszel risk ratio over exact distances 5..80, same unit versus the
next unit. Computed for all words, and for rare words (2-12 tokens in the stratum).
Units (pages) are resampled in blocks of 4 for intervals.
"""
import sys
from collections import Counter, defaultdict

import numpy as np

from investigation.common import *

rng = np.random.default_rng(1)


def near_codes(vocab):
    """codes i*V+j for pairs at edit distance exactly 1"""
    idx = {w: i for i, w in enumerate(vocab)}
    V, out = len(vocab), set()
    buckets = defaultdict(list)
    for w, i in idx.items():
        for k in range(len(w)):
            buckets[w[:k] + "*" + w[k + 1:]].append(i)
            j = idx.get(w[:k] + w[k + 1:])
            if j is not None and j != i:
                out.add(i * V + j); out.add(j * V + i)
    for b in buckets.values():
        for i in b:
            for j in b:
                if i != j:
                    out.add(i * V + j)
    return np.array(sorted(out))


def jump(units, dmin=5, dmax=80, boot=200):
    """units: list of token lists in reading order"""
    toks = [w for u in units for w in u]
    uid = np.repeat(np.arange(len(units)), [len(u) for u in units])
    f = Counter(toks); vocab = sorted(f); ix = {w: i for i, w in enumerate(vocab)}
    w = np.array([ix[x] for x in toks]); V = len(vocab)
    fr = np.array([f[x] for x in vocab])
    near = near_codes(vocab)
    U, D = len(units), dmax - dmin + 1
    kinds = ("all", "rare", "near", "nearrare")
    M = {k: np.zeros((2, D, U)) for k in kinds}; N = np.zeros((2, D, U))
    for t, d in enumerate(range(dmin, dmax + 1)):
        a, b = w[:-d], w[d:]; rel = uid[d:] - uid[:-d]
        eq = a == b
        nr = np.isin(a.astype(np.int64) * V + b, near)
        rare = (fr[a] <= 12) & (fr[b] <= 12)
        for r in (0, 1):
            s = rel == r; u = uid[:-d][s]
            N[r, t] = np.bincount(u, minlength=U)
            for k, m in zip(kinds, (eq, eq & rare, nr, nr & rare)):
                M[k][r, t] = np.bincount(u, m[s], minlength=U)
    def rr(sel):
        n = N[:, :, sel].sum(-1); T = n.sum(0); ok = T > 0; o = {}
        for k in kinds:
            m = M[k][:, :, sel].sum(-1)
            x = (m[0] * n[1])[ok] / T[ok]; y = (m[1] * n[0])[ok] / T[ok]
            o[k] = x.sum() / y.sum() if y.sum() else np.nan
        return o
    est = rr(np.arange(U)); bs = defaultdict(list); nb = int(np.ceil(U / 4))
    for _ in range(boot):
        st = rng.integers(0, U, nb)
        r = rr((st[:, None] + np.arange(4)).ravel()[:U] % U)
        for k in kinds: bs[k].append(r[k])
    return {k: [round(float(est[k]), 2), *np.nanpercentile(bs[k], [2.5, 97.5]).round(2).tolist()] for k in kinds} | {
        "same_pairs_all": int(M["all"][0].sum()), "tokens": len(toks), "units": U}


def pages(lines):
    d = {}
    for x in lines: d.setdefault(x.page, []).extend(x.words)
    return list(d.values())


def paras(lines):
    d = {}
    for x in lines: d.setdefault(x.para, []).extend(x.words)
    return list(d.values())


def pour(entries, sizes):
    """one entry per page, truncated to that page's length"""
    out = []
    for e, n in zip(entries, sizes): out.append(e[:n])
    return out


if __name__ == "__main__":
    res = {}
    for ed in ("ZL", "IT"):
        HA = voynich(ed, L="A", H="1", I="H"); res[f"{ed} HerbalA/hand1 page"] = jump(pages(HA))
        res[f"{ed} HerbalB/hand2 page"] = jump(pages(voynich(ed, L="B", H="2", I="H")))
        res[f"{ed} Stars/hand3 page"] = jump(pages(voynich(ed, L="B", H="3", I="S")))
        res[f"{ed} Stars/hand3 para"] = jump(paras(voynich(ed, L="B", H="3", I="S")))
    sizes = [len(p) for p in pages(voynich("ZL", L="A", H="1", I="H"))]
    ent = [tokens(b) for b in macer().values()]
    res["MSG macer: one plant per page"] = jump(pour([e for e in ent], sizes))
    # weaker layout: long plants give two pages; keeps topic for two pages
    cont = tokens(natural_text("la_macer_herbal")); out, i = [], 0
    for n in sizes: out.append(cont[i:i + n]); i += n
    res["MSG macer: page cuts ignore plants"] = jump(out)
    import re
    for n in ("la_apicius_recipes", "it_artusi_recipes"):
        body = natural_text(n)
        if n.startswith("la"):
            ps = [tokens(x) for x in re.split(r"\n\s*\n", body)]
        else:
            ps = [tokens(x) for x in re.split(r"\n\s*\n\d+\. ", body)]
        ps = [p[:120] for p in ps if len(p) >= 25][:300]
        res[f"MSG {n}: recipe units"] = jump(ps)
    ok = {x.page for x in voynich("ZL", L="A", H="1", I="H")}; st = {x.page for x in voynich("ZL", L="B", H="3", I="S")}
    for g in generated_names():
        G = generated(g)
        a = [x for x in G if x.page in ok]
        res[f"{'MSG' if 'naibbe' in g else 'NONE'} {g}: HerbalA pages"] = jump(pages(a))
        b = [x for x in G if x.page in st]
        if b: res[f"{'MSG' if 'naibbe' in g else 'NONE'} {g}: Stars paras"] = jump(paras(b))
    for k, v in res.items(): print(f"{k:42s}", {a: b for a, b in v.items()})
    save("r1_seman_pagejump", res)
