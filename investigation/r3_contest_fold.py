"""Joined contest, side check: can a folded 4x2 edge cipher show Rule 2 (sh- then q-) at all, and how must its glyphs be dealt?

r3_contest_run ZL0: F4h@1.0 passes the 15 statistics, but its texts show too little sh-then-q (log observed/expected median
0.10, 95% range -0.18 to 0.29, manuscript 0.42 on the held-out half). A letter fixes the CLASS of the next first glyph, so q
can follow sh more often only by winning inside its own class. Here the deal of glyphs to 4 first-glyph classes is varied at
the fitted parameters: 120 random deals with class entropy >= 1.8 of 2 bits; per deal 2 texts; Rule 2 measured in reading order.
QUESTION: does the excess depend on whether q shares its class with another common glyph (o, ch, a, d)?
RULE: a deal 'can show Rule 2' if its mean excess >= 0.30. Exploratory, generator only (no new manuscript value).
"""
import json

import numpy as np

from investigation import r3_contest_lib as X, r3_contest_run as R

if __name__ == "__main__":
    C = R.corpus(); th = np.array(json.loads((X.OUT / "ms_ZL0.json").read_text())["cells"]["F4h@1.0"]["theta"]); A, t = C.a["A"], C.ids[C.half0]
    m = np.bincount(A[t], minlength=len(C.uA)) + .1; rng = np.random.default_rng(4); g = {x: i for i, x in enumerate(C.uA)}; big = ["o", "q", "ch", "sh", "a", "d", "l", "y"]; rows = []
    keep = C.glyph_deals(1, 2, True, rng); rows = []
    while len(rows) < 120:
        # start from random classes for the heavy glyphs, so that q can sit with o or ch; accept balanced deals only
        d = rng.integers(0, 4, len(m)); q = np.bincount(d, weights=m, minlength=4) / m.sum(); H = -(q[q > 0] * np.log2(q[q > 0])).sum()
        if H < 1.8:
            continue
        C._tab[(0, 4)] = ([d], [d], m); e = [R.ratio(X.shq(C, C.make(th, X.CELL["F4h@1.0"], 50 + 7 * i, X.UNSEEN[i])))["sh>q"] for i in range(2)]
        rows.append((float(np.mean(e)), H, [x for x in big if x != "q" and d[g[x]] == d[g["q"]]], d.tolist()))
    e = np.array([r[0] for r in rows])
    for x in ("o", "ch", "sh", "a", "d", "l", "y"):
        k = np.array([x in r[2] for r in rows]); print(f"q with {x}: n {k.sum()} mean excess {e[k].mean():.2f}; without {e[~k].mean():.2f}")
    print("share of deals >= .30:", (e >= .3).mean(), "quantiles", np.percentile(e, [2.5, 50, 97.5]).round(2)); rows.sort(key=lambda r: -r[0])
    for r in rows[:8]:
        print(round(r[0], 2), round(r[1], 2), r[2])
    (X.OUT / "fold.json").write_text(json.dumps(rows))
