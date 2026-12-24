"""Two repairs to r3_breaks_map / r3_breaks_cycle2, and the size of the masked control.

MAP AGAIN with place. The firm cells of the along-line map were found against a null without place in the line. sh- words come
early in lines, which alone raises sh>anything. Here the null holds Rule 1 and how often each class falls in each sixth of the
line; same discovery and confirmation by halves of the sheets. A rule stands only if it is firm in ZL and IT here as well.
PHASE CONTROL. The first planted cycles were one-step rules, which the null of the cycle test absorbs by design, so their
detection is no measure of power. Here each line gets a hidden random phase h, and slot i draws from the line's remaining
words with weight e^b for class group (h + i) mod 4 or mod 3. Power for b = .5, 1, 1.5: z of X at distances 2-5, z of same-class
returns. A sham plant (b = 0) must give z near 0.
Run: python -m investigation.r3_breaks_final
"""
import json

import numpy as np

from investigation import r2_edge_lib as E
from investigation import r3_breaks_lib as B
from investigation import r3_breaks_map as M
from investigation.common import save
from investigation.r3_breaks_cycle2 import Placed

C, NC = B.CLASSES, len(B.CLASSES)


class NoTable(Placed):
    """Rule 1 (wide) + place, no first-to-first table."""

    TERMS = [("L", "F"), ("L2", "F"), ("L", "F2")]


def phase(t, b, period, rng):
    g = M.GROUP if period == 4 else np.array([0, 0, 1, 2, 2, 2, 2, 2, 2, 2])
    s = object.__new__(E.Text); s.__dict__.update(t.__dict__); o = t.order()
    for k in np.nonzero(t.clean & (t.n > 3))[0]:
        rest = list(range(1, t.n[k] - 1)); h = rng.integers(period); new = []
        for i in range(len(rest)):
            w = np.exp(b * (g[t.F[k, rest]] == (h + i) % period)); new.append(rest.pop(rng.choice(len(rest), p=w / w.sum())))
        o[k, 1:t.n[k] - 1] = new
    for a in ("F", "L", "F2", "L2"): setattr(s, a, np.take_along_axis(getattr(t, a), o, 1))
    return s


def main():
    out = {}; rng = np.random.default_rng(9); base = M.text("ZL")
    for ed in ("ZL", "IT"):
        t = base if ed == "ZL" else M.text(ed); half = E.sheet_half(t); O, e, z = [], [], []; full = {}
        for h in (0, 1):
            o = n = 0
            for b in E.BLOCK:
                rows = (t.block == b) & (half == h); r = NoTable(t, rows, rng); m = np.array([M.table(t, r.sample(45), rows) for _ in range(80)]); w = M.table(t, t.order(), rows)
                o = o + w; n = n + m; full[b] = full.get(b, 0) + np.array([w, m.mean(0)])
            a, q = M.zs(o, n); O.append(o); e.append(a); z.append(q)
        s = M.show(M.search(z), O, e, z)
        s["by block"] = {c.split()[0]: {b: f"{int(full[b][0][M.LAB.index(c.split()[0])])}/{full[b][1][M.LAB.index(c.split()[0])]:.0f}" for b in full} for c in s["firm"]}
        r = (O[0] + O[1]) / (e[0] + e[1]); s["ratios among ch sh q o gal"] = {f"{u}>{v}": round(float(r[C.index(u) * NC + C.index(v)]), 2) for u in ("ch", "sh", "q", "o", "gal") for v in ("ch", "sh", "q", "o", "gal")}
        out[f"map with place {ed}"] = s; print(ed, *[f"\n   {k}: {v}" for k, v in s.items()], flush=True)
    for b, p in ((0, 4), (.5, 4), (1, 4), (1.5, 4), (1, 3)):
        t = phase(base, b, p, rng); obs, nul = {k: 0 for k in range(2, 6)}, {k: 0 for k in range(2, 6)}
        for bl in E.BLOCK:
            rows = t.block == bl; r = Placed(t, rows, rng); S = [r.sample(45) for _ in range(40)]
            for k in obs: obs[k] = obs[k] + M.table(t, t.order(), rows, k); nul[k] = nul[k] + np.array([M.table(t, q, rows, k) for q in S])
        res = {}
        for k in obs:
            n = nul[k]; ee = n.mean(0); sd = np.sqrt(np.maximum(n.var(0, ddof=1), .25 * ee) + 1e-9); ok = ee >= 5
            X = lambda c: float((((c - ee) / sd)[ok] ** 2).mean()); D = lambda c: float((c - ee)[::NC + 1].sum() / ee.sum() * 100); xs, ds = [X(c) for c in n], [D(c) for c in n]
            res[k] = {"X": round(X(obs[k]), 2), "X z": round((X(obs[k]) - np.mean(xs)) / np.std(xs), 1), "same class %": round(D(obs[k]), 2), "same z": round((D(obs[k]) - np.mean(ds)) / np.std(ds), 1)}
        out[f"phase control b={b} period {p}"] = res; print("phase", b, p, res, flush=True)
    F1, F2 = np.zeros(NC), np.zeros(NC); rs = B.rows("ZL")
    for r in rs:
        w = [x for q in r.parts for x in q]
        if w and w[0] and not r.start: F1[C.index(B.cls(w[0]))] += 1
        for x in w[1:-1]:
            if x: F2[C.index(B.cls(x))] += 1
    out["least share of line-first words overwritten"] = round(float(np.abs(F1 / F1.sum() - F2 / F2.sum()).sum() / 2), 3); print(out["least share of line-first words overwritten"])
    save("r3_breaks_final", json.loads(json.dumps(out, default=float)))


if __name__ == "__main__":
    main()
