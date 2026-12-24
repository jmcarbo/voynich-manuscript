"""Review (statistics), breaks: is the line-break test of Rule 2 powered in the manuscript's OWN margins?

No generator. Keep the manuscript's line-last words and line-first words; re-pair them inside block x page (so page style, line-end
and line-start habits are all kept exactly) by Metropolis under a weight psi^[sh then q-]. psi = 1 is the restart hypothesis
with real margins, psi = the within-line odds ratio is the carried hypothesis. The same estimator (conditional odds ratio,
block x last glyph, sh- against the rest without q-) is applied to 400 re-pairings of each. Also psi for the weaker first-to-second-word value 1.30,
because the rule is weak near a line's first word. A second estimator: the statistic pooled over ZL and IT is not independent, so not used.
Also: the size of a carry-over that the data still allow (one-sided 95% limit) and the same for Rule 1 (last y then q-).
Run: python -m investigation.r3_review_stats_breakpower
"""
from collections import defaultdict

import numpy as np

from investigation import r3_breaks_lib as B

rng = np.random.default_rng(3)
REST = [c for c in B.CLASSES if c not in ("sh", "q")]


def orr(a, l, b, bl):
    T = defaultdict(lambda: np.zeros((2, 2)))
    for x, g, y, k in zip(a, l, b, bl):
        if x != "q":
            T[(k, g)][int(x == "sh"), int(y == "q")] += 1
    m = B.mh(T); return B.cond(T)[0], m["obs"], m["exp"]


for ed in ("ZL", "IT"):
    ps = B.pairs(B.rows(ed)); br = [p for p in ps if p.kind == "break"]; wi = [p for p in ps if p.kind == "within"]
    f = lambda q: (np.array([B.cls(p.a) for p in q]), np.array([B.last(p.a) for p in q]), np.array([B.cls(p.b) for p in q]), np.array([p.block for p in q]))
    a, l, b, bl = f(br); psi0 = orr(*f(wi))[0]; obs = orr(a, l, b, bl); print(ed, "within", psi0, "break OR, obs, exp", obs, "n", len(br))
    pg = defaultdict(list)
    for i, p in enumerate(br):
        pg[p.page].append(i)
    G = [np.array(v) for v in pg.values() if len(v) > 1]; w = np.array([len(g) for g in G]); w = w / w.sum(); sh = a == "sh"
    # Rule 1 must hold in neither or both: re-pairing drops it at the break, as observed (strength .06)
    for name, psi in (("restart 1", 1.0), ("weak 1.30", 1.30), ("half (log)", psi0 ** .5), ("carried", psi0)):
        out = []
        for r in range(400):
            q = (b == "q").copy()
            for g in G:
                q[g] = q[rng.permutation(g)]
            gi = rng.choice(len(G), size=12000, p=w); u = rng.random((12000, 3)); lp = np.log(psi)
            for k in range(12000):
                g = G[gi[k]]; i, j = g[int(u[k, 0] * len(g))], g[int(u[k, 1] * len(g))]
                if q[i] != q[j] and sh[i] != sh[j]:
                    d = lp * (1 if (q[j] and sh[i]) or (q[i] and sh[j]) else -1)
                    if d >= 0 or u[k, 2] < np.exp(d):
                        q[i], q[j] = q[j], q[i]
            out.append(orr(a, l, np.where(q, "q", "o"), bl)[:2])
        o = np.array(out); print(f"   {name:10s} psi {psi:.2f}: OR 2.5/50/97.5% {np.percentile(o[:,0],[2.5,50,97.5]).round(2)} count {np.percentile(o[:,1],[2.5,50,97.5])} | P(OR <= observed) {np.mean(o[:,0] <= obs[0]):.3f} P(count <= observed) {np.mean(o[:,1] <= obs[1]):.3f}", flush=True)
