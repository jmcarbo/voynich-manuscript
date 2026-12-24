"""Are the writer's favourite words set per folded SHEET rather than per page, topic or quire?

Unit: a leaf (both sides pooled) inside one Currier variety, hand and section. Score: covariance
of relative rates of the 15 commonest words (as r1_prior_scale), for
  conjugate      the two leaves of one sheet that are NOT neighbours in the bound order,
  neighbour      consecutive leaves belonging to different sheets,
  same quire     all other pairs in the quire.
Test: re-pair the right-hand leaves of each quire at random (20,000 draws), all sheets.
  N, K, C read in bound order, one topic a page: neighbour >= conjugate, conjugate ~ same quire.
  Written (S, G, or a scribe's changing choices in N, C) one loose sheet at a time:
     conjugate >> neighbour ~ same quire.
  A bound order that is not the original, with sheets once consecutive: also conjugate high.
Words ranked 16-60 are scored too. Leave-one-quire-out range is given. Controls: natural texts
and generators in the same pages. v12 was given sheet effects by design; v13 was not reviewed.
This follows from a pattern first seen in r1_prior_scale, so it is a check, not a blind test.
"""

import re
import sys
from collections import defaultdict

import numpy as np

from investigation.common import generated, natural, save, voynich, words
from investigation.r1_prior_topics import STRATA


def leaves(lines, lo, hi):
    types, n = np.unique(words(lines), return_counts=True)
    best = np.argsort(-n, kind="stable")[lo:hi]
    col, p = {types[b]: i for i, b in enumerate(best)}, n[best] / n.sum()
    c, size, meta = defaultdict(lambda: np.zeros(len(best))), defaultdict(int), {}
    for x in lines:
        leaf = int(re.match(r"f(\d+)", x.page)[1])
        for w in x.words:
            if w in col:
                c[leaf][col[w]] += 1
        size[leaf] += len(x.words)
        meta[leaf] = (x.meta.get("Q"), x.meta.get("B"))
    ids = sorted(l for l in size if size[l] >= 40)
    r = np.array([(c[l] / size[l] - p) / p for l in ids])
    return ids, [meta[l] for l in ids], (r * p / p.sum()) @ r.T


def score(lines, lo=0, hi=15, draws=20000):
    ids, meta, cov = leaves(lines, lo, hi)
    n = len(ids)
    kinds, pairs = defaultdict(list), []
    for i in range(n):
        for j in range(i + 1, n):
            if meta[i][0] != meta[j][0]:
                continue
            if meta[i] == meta[j]:
                pairs.append((i, j))
                kinds["conjugate, adjacent" if ids[j] - ids[i] == 1 else "conjugate"].append((meta[i][0], cov[i, j]))
            else:
                kinds["neighbour" if ids[j] - ids[i] == 1 else "same quire"].append((meta[i][0], cov[i, j]))
    out = {k: [float(np.mean([c for _, c in v])), len(v)] for k, v in kinds.items()}
    obs = np.mean([cov[i, j] for i, j in pairs])
    groups = defaultdict(list)
    for i, j in pairs:
        groups[meta[i][0]].append((i, j))
    rng = np.random.default_rng(0)
    null = np.zeros(draws)
    for g in groups.values():
        a, b = np.array(g).T
        perm = np.argsort(rng.random((draws, len(b))), 1)
        null += cov[a[None], b[perm]].sum(1)
    null /= len(pairs)
    out["all sheets"] = float(obs)
    out["re-paired mean"] = float(null.mean())
    out["p"] = float((1 + (null >= obs - 1e-12).sum()) / (draws + 1))
    loo = [np.mean([c for h, c in kinds["conjugate"] if h != q]) - np.mean([c for h, c in kinds["neighbour"] + kinds["same quire"] if h != q])
           for q in groups if any(h != q for h, _ in kinds["conjugate"]) and len(groups) > 1]
    out["leave-one-quire-out contrast"] = [float(min(loo)), float(max(loo))] if loo else None
    by = {q: (round(float(np.mean([cov[i, j] for i, j in g])), 2), len(g)) for q, g in groups.items()}
    out["by quire"] = {str(k): v for k, v in by.items()}
    return out


def main():
    res = {"docstring": __doc__}

    def show(name, r):
        res[name] = r
        f = lambda k: "%.3f/%d" % tuple(r[k]) if k in r else "-"
        print(f"{name:26s} conj {f('conjugate')}  conj-adj {f('conjugate, adjacent')}  neighbour {f('neighbour')}  quire {f('same quire')}"
              f"  | sheets {r['all sheets']:.3f} vs {r['re-paired mean']:.3f} p={r['p']:.5f} loo {r['leave-one-quire-out contrast']}", flush=True)

    keep = {k: {x.page for x in voynich(**w)} for k, w in STRATA.items()}
    for ed in ("ZL", "IT"):
        for k, where in STRATA.items():
            for tag, lo, hi in (("top15", 0, 15), ("16-60", 15, 60)):
                show(f"{ed}/{k}/{tag}", score(voynich(ed, **where), lo, hi))
    print("by quire ZL/A1H", res["ZL/A1H/top15"]["by quire"])
    for n in ("naibbe_pliny", "v13", "v12"):
        show(n + "/A1H", score([x for x in generated(n) if x.page in keep["A1H"]]))
    vals = []
    for n in ("la_vulgate_nt", "la_pliny", "la_abbrev_pliny", "en_culpeper_herbal", "de_luther_nt", "it_artusi_recipes",
              "it_dante", "la_apicius_recipes", "ar_avicenna", "ar_quran", "he_nt", "cu_marianus", "tl_nt", "mi_nt",
              "fi_kalevala", "tr_nt", "zh_pinyin_matthew"):
        show(n + "/A1H", score([x for x in natural(n) if x.page in keep["A1H"]], draws=2000))
    save("r1_prior_sheet", res)


if __name__ == "__main__":
    sys.exit(main())
