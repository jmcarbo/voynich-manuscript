"""Within-text null for the page jump: slide every page cut by the same offset.

If a page is a unit of subject (N,K) or of copying from the visible page (S), the
same-page excess is largest when the cuts sit where they really are. T,G: no peak.
Exact repeats of rare words speak for topics; near-forms (edit distance 1) speak for
copying. Offsets 12..(mean page-12) tokens are the null. Also reports the share of
the null at or above the true cut, for the manuscript and all controls.
"""
from investigation.r1_seman_pagejump import *


def shifted(units, k):
    toks = [w for u in units for w in u]; toks = toks[k:] + toks[:k]
    out, i = [], 0
    for u in units: out.append(toks[i:i + len(u)]); i += len(u)
    return out


def shift_test(units):
    m = int(np.mean([len(u) for u in units])); obs = jump(units, boot=1)
    # shifting tokens backwards while keeping page lengths; lengths vary, so large shifts also decorrelate
    ks = [k for k in range(12, m * 12, max(1, m // 5)) if 12 <= k]
    nul = [jump(shifted(units, k), boot=1) for k in ks]
    o = {}
    for key in ("all", "rare", "near", "nearrare"):
        v = np.array([n[key][0] for n in nul]); e = obs[key][0]
        o[key] = dict(true=e, null_mean=round(float(v.mean()), 2), null_sd=round(float(v.std()), 2),
                      z=round(float((e - v.mean()) / v.std()), 1), p=round(float((1 + (v >= e).sum()) / (1 + len(v))), 3))
    return o


if __name__ == "__main__":
    res = {}
    for ed in ("ZL", "IT"):
        res[f"{ed} HerbalA/1"] = shift_test(pages(voynich(ed, L="A", H="1", I="H")))
        res[f"{ed} HerbalB/2"] = shift_test(pages(voynich(ed, L="B", H="2", I="H")))
        res[f"{ed} Bio/2"] = shift_test(pages(voynich(ed, L="B", H="2", I="B")))
        res[f"{ed} Stars/3 para"] = shift_test(paras(voynich(ed, L="B", H="3", I="S")))
    sizes = [len(p) for p in pages(voynich("ZL", L="A", H="1", I="H"))]
    res["MSG macer/plant page"] = shift_test(pour([tokens(b) for b in macer().values()], sizes))
    import re
    ps = [tokens(x) for x in re.split(r"\n\s*\n", natural_text("la_apicius_recipes"))]
    res["MSG apicius recipes, 95 x page size"] = shift_test(pour([p for p in ps if len(p) >= 40][20:115], sizes))
    ps = [tokens(x) for x in re.split(r"\n\s*\n\d+\. ", natural_text("it_artusi_recipes"))]
    res["MSG artusi recipes, 95 x page size"] = shift_test(pour([p for p in ps if len(p) >= 40][20:115], sizes))
    ok = {x.page for x in voynich("ZL", L="A", H="1", I="H")}
    for g in generated_names():
        res[f"{'MSG' if 'naibbe' in g else 'NONE'} {g} HerbalA pages"] = shift_test(pages([x for x in generated(g) if x.page in ok]))
    for k, v in res.items():
        print(f"{k:38s}", "  ".join(f"{a}: {b['true']}/{b['null_mean']}±{b['null_sd']} p{b['p']}" for a, b in v.items()))
    save("r1_seman_pageshift", res)
