"""Reviewer: which physical unit carries the effect?
 1 seman-7 says the PAGE is a unit because likeness falls across a page break. Half of all page breaks (verso to
   next recto) are also sheet changes. Split breaks: same leaf (r to v) against new leaf (v to r).
   Page a unit: both fall. Leaf/sheet the unit: only the second falls.
 2 seman-6: does zodiac label style drift panel by panel, or change with the folded sheet/folio?
   Partial correlation of panel likeness with distance among pairs on DIFFERENT folios, and same-folio excess.
 3 seman-3: how many independent sheets do f87, f90, f93, f96 make?
"""
from collections import defaultdict
import re

import numpy as np

from investigation.common import macer, save, tokens, voynich
from investigation.r1_seman_pagejump import near_codes
from investigation.r1_prior_topics import by_plant

out = {}; rng = np.random.default_rng(3)


def breaks(L, dmin=5, dmax=60, B=500):
    pg = {}
    for x in L: pg.setdefault(x.page, []).extend(x.words)
    P = list(pg); w = [t for p in P for t in pg[p]]; u = np.repeat(np.arange(len(P)), [len(pg[p]) for p in P]); voc = sorted(set(w)); ix = {t: i for i, t in enumerate(voc)}; a = np.array([ix[t] for t in w]); V = len(voc); near = near_codes(voc)
    leaf = [re.match(r"f(\d+)([rv])", p).groups() for p in P]; kind = np.full(len(P), -1)
    for i in range(len(P) - 1):
        same = leaf[i][0] == leaf[i + 1][0]; nxt = int(leaf[i + 1][0]) - int(leaf[i][0]) == 1 and leaf[i][1] == "v" and leaf[i + 1][1] == "r"
        kind[i] = 1 if same else 2 if nxt else -1
    M = np.zeros((3, dmax - dmin + 1, len(P), 3))
    for t, d in enumerate(range(dmin, dmax + 1)):
        x, y, s, r = a[:-d], a[d:], u[:-d], u[d:]; k = np.where(r == s, 0, np.where(r == s + 1, kind[s], -1)); eq = x == y; nr = np.isin(x.astype(np.int64) * V + y, near)
        for c in range(3):
            q = k == c
            for j, m in enumerate((np.ones(len(x)), eq, nr)): M[c, t, :, j] = np.bincount(s[q], m[q], len(P))
    def rr(wt, c, j):
        Z = np.tensordot(M, wt, (2, 0)); n0, n1 = Z[0, :, 0], Z[c, :, 0]; ok = (n0 > 0) & (n1 > 0); T = n0 + n1; return ((Z[0, :, j] * n1)[ok] / T[ok]).sum() / max(((Z[c, :, j] * n0)[ok] / T[ok]).sum(), 1e-9)
    w0 = np.ones(len(P)); W = rng.multinomial(len(P), w0 / len(P), B); r = {}
    for c, cn in ((1, "recto-verso, same leaf"), (2, "verso-recto, new leaf")):
        for j, jn in ((1, "exact"), (2, "near")): r[f"{jn} | {cn}"] = [round(float(rr(w0, c, j)), 2), *np.percentile([rr(b, c, j) for b in W], [2.5, 97.5]).round(2).tolist()]
    return r


for ed in ("ZL", "IT"):
    for n, w in {"HerbA h1": dict(L="A", H="1", I="H"), "Bio h2": dict(L="B", H="2", I="B"), "Stars h3": dict(L="B", H="3", I="S")}.items(): out[f"1 {ed} {n}"] = r = breaks(voynich(ed, **w)); print(ed, n, r)
out["1 macer one plant a page"] = r = breaks(by_plant(voynich("ZL", L="A", H="1", I="H"))); print("macer", r)

import io, contextlib
from investigation.r1_seman_cohesion import ORDER, residual, rings
fol = [re.match(r"f(\d+)", p)[1] for p in ORDER]
for ed in ("ZL", "IT"):
    z = defaultdict(list)
    for p, r in rings(ed): z[p] += r
    G = [z[p] for p in ORDER]; ws = [x for g in G for x in g]; R = residual(ws); g = np.repeat(np.arange(12), [len(x) for x in G]); C = np.array([[R[np.ix_(g == a, g == b)].mean() for b in range(12)] for a in range(12)])
    iu = np.triu_indices(12, 1); D = abs(iu[0] - iu[1]); same = np.array([fol[a] == fol[b] for a, b in zip(*iu)]); v = C[iu]
    r = {"all r": np.corrcoef(v, D)[0, 1], "different folio r": np.corrcoef(v[~same], D[~same])[0, 1], "same folio mean": v[same].mean(), "adjacent, other folio mean": v[~same & (D == 1)].mean(), "other folio mean": v[~same].mean(), "same folio r": np.corrcoef(v[same], D[same])[0, 1]}
    # permute whole folios in book order: 4 folios, 24 orders
    from itertools import permutations
    F = [[i for i in range(12) if fol[i] == f] for f in dict.fromkeys(fol)]; stat = []
    for q in permutations(range(len(F))):
        o = [i for k in q for i in F[k]]; X = C[np.ix_(o, o)][iu]; stat.append(np.corrcoef(X[~same], D[~same])[0, 1] if False else np.corrcoef(X, D)[0, 1])
    r["folio-order permutation p (of 24)"] = np.mean(np.array(stat) <= stat[0] + 1e-12); out[f"2 {ed}"] = {k: round(float(x), 3) for k, x in r.items()}; print(ed, out[f"2 {ed}"])
    ft = {"al/ar": lambda w: "al" in w or "ar" in w, "ee/ed/eo": lambda w: "ee" in w or "ed" in w or "eo" in w}
    out[f"2 {ed} by panel"] = {p: [round(float(np.mean([f(w) for w in z[p]])), 2) for f in ft.values()] for p in ORDER}; print(out[f"2 {ed} by panel"])
m = {x.page: (x.meta["Q"], x.meta["B"]) for x in voynich() if re.match(r"f(87|90|93|96)", x.page)}; out["3 late herbal bifolia"] = {k: "/".join(v) for k, v in m.items()}; print(out["3 late herbal bifolia"])
save("r1_review_stats_units", out)
