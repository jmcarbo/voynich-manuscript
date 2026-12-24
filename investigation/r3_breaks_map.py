"""The whole first-to-first table, a search for further rules, and a test for a writing cycle.

MAP 1 (along lines). Cell u>v = word starting u, next word starting v, interior pairs, blocks A1, B2, B3. Null: every line
  keeps its own words, which are re-ordered under a fitted Rule 1 that may read the last two and first two glyphs
  (r2_edge_lib.Rule, wide), fitted separately in each half of the sheets. Discovery on half 0, confirmation on half 1.
MAP 2 (down the page). Cell u>v = line starting u, next line of the same paragraph starting v; paragraph-first lines left
  out. Null: line-first words permuted among such lines of a page. Prompted by an unplanned result of r3_breaks_anatomy
  (a line starting q- above one starting sh-), which used all sheets, so for that cell only the half without the
  discovery role is informative and even that is not independent of having looked. Lags 2 and 3 as reference.
RULE for both: a cell is found if Benjamini-Hochberg at 5% over all cells tested in half 0 passes; confirmed if half 1 has the
  same sign and p < .05 / (cells found), one-sided. The roles of the halves are then swapped; 'firm' = confirmed both ways.
  p from the normal tail of z. Message-free v12, whose generator holds no first-to-first rule, gives the false-alarm rate.
CYCLE. If start classes run round a cycle, the same class returns at a preferred distance and order at distance 2-5 exceeds
  what neighbour rules imply. Null 2 = Rule 1 plus the complete first-to-first table, own words per line. Statistic per
  distance k = 2..5: X_k = mean z^2 over cells with expected count >= 5, and D_k = sum of (observed - expected) over the
  diagonal in % of pairs; both compared with the same statistics of null texts. Positive control: each line's words are
  re-ordered so that the next word is drawn with weight e^b in favour of the next of four class groups (ch sh | q | o gal
  | rest), b = 0.5 and 1. PREDICTION: no cycle; small X_2 excess at most.
Run: python -m investigation.r3_breaks_map map | cycle
"""
import json
import sys

import numpy as np
from scipy.stats import norm

from investigation import r2_edge_lib as E
from investigation import r3_breaks_lib as B
from investigation.common import Line, generated, save, voynich

C = B.CLASSES; NC = len(C); LAB = [f"{u}>{v}" for u in C for v in C]


def text(name):
    src = [Line(x.page, x.para, y.words, x.start, x.end, x.meta, x.clean) for x, y in zip(voynich(), generated("v12"))] if name == "v12" else voynich(name)
    t = E.Text(src); m = t.mask
    F = np.zeros(t.shape, int); F[m] = [C.index(B.cls(w)) for x in t.lines for w in x.words]; t.F = F
    return t


class Rule(E.Rule):
    """E.Rule with a chosen list of terms; ('F','F') is the first-to-first table."""

    def __init__(self, t, rows, rng, terms, rounds=12, steps=60):
        self.t, self.rng, self.terms = t, rng, terms
        self.rows = np.nonzero(rows & t.clean & (t.n > 3))[0]
        self.G = [np.zeros((getattr(t, a).max() + 1, getattr(t, b).max() + 1)) for a, b in terms]
        self.n, self.width = t.n[self.rows], t.shape[1]
        self.J = np.arange(self.width - 1) < (self.n - 1)[:, None]
        self.ord = np.tile(np.arange(self.width), (len(self.rows), 1)); obs = self.counts(self.ord); self.run(200)
        for k in range(rounds):
            got = [np.zeros_like(g) for g in self.G]; m = 6 if k < rounds - 4 else 15
            for _ in range(m):
                self.run(steps // 3)
                for g, c in zip(got, self.counts(self.ord)): g += c / m
            for G, o, g in zip(self.G, obs, got): G += (0.9 if k < 8 else 0.5) * np.log((o + .5) / (g + .5))


def table(t, order, rows, lag=1):
    r, i = E.slots(t, lag, rows); F = t.take("F", order)
    return np.bincount(F[r, i] * NC + F[r, i + lag], minlength=NC * NC).astype(float)


def zs(o, n):
    e = n.mean(0); z = (o - e) / np.sqrt(np.maximum(n.var(0, ddof=1), .25 * e) + 1e-9)
    return e, np.where(e >= 5, z, np.nan)


def bh(p, q=.05):
    k = np.nonzero(~np.isnan(p))[0]; s = k[np.argsort(p[k])]; ok = np.nonzero(p[s] <= q * np.arange(1, len(s) + 1) / len(s))[0]
    return s[:ok[-1] + 1] if len(ok) else s[:0]


def search(z):
    """z: list of two half z-vectors. Returns firm, one-way cells and number tested."""
    won = []
    for a, b in ((0, 1), (1, 0)):
        f = bh(2 * norm.sf(np.abs(z[a]))); won.append({int(c) for c in f if norm.sf(z[b][c] * np.sign(z[a][c])) < .05 / len(f)})
        won.append({int(c) for c in f})
    return {"tested": int((~np.isnan(z[0])).sum()), "found in half 0, half 1": [len(won[1]), len(won[3])], "firm": won[0] & won[2], "one way": (won[0] | won[2]) - (won[0] & won[2])}


def show(s, o, e, z):
    for k in ("firm", "one way"):
        s[k] = [f"{LAB[c]} {int(o[0][c] + o[1][c])}/{e[0][c] + e[1][c]:.0f} z {z[0][c]:.1f} {z[1][c]:.1f}" for c in sorted(s[k], key=lambda c: -abs(z[0][c] + z[1][c]))]
    return s


def starts(lines_, half_of, reps=1000, lag=1, seed=1):
    """Map 2: line-first classes down the page."""
    rng = np.random.default_rng(seed); by = {}
    for x in lines_:
        by.setdefault(x.page, []).append(x)
    O, N = np.zeros((2, NC * NC)), np.zeros((2, reps, NC * NC))
    for pg, xs in by.items():
        f = np.array([C.index(B.cls(x.words[0])) for x in xs]); free = np.array([not x.start for x in xs]); par = np.array([x.para for x in xs])
        i = np.arange(len(xs) - lag); i = i[free[i] & free[i + lag] & (par[i] == par[i + lag])]; h = half_of.get(str(xs[0].meta.get("Q")) + str(xs[0].meta.get("B")), None)
        if h is None or len(i) == 0: continue
        O[h] += np.bincount(f[i] * NC + f[i + lag], minlength=NC * NC); k = np.nonzero(free)[0]
        P = np.tile(f, (reps, 1)); P[:, k] = rng.permuted(P[:, k], axis=1)
        c = P[:, i] * NC + P[:, i + lag]
        np.add.at(N[h], (np.arange(reps)[:, None], c), 1)
    e, z = zip(*[zs(O[h], N[h]) for h in (0, 1)]) if True else None
    return O, e, list(z), N


def do_map(names):
    out = {}
    for name in names:
        t = text(name); half = E.sheet_half(t); rng = np.random.default_rng(6); O, e, z, zb = [], [], [], {}
        ns = {b: 0 for b in E.BLOCK}; full = {}
        for h in (0, 1):
            tot = 0; o = 0
            for b in E.BLOCK:
                rows = (t.block == b) & (half == h); r = Rule(t, rows, rng, [("L", "F"), ("L2", "F"), ("L", "F2")])
                n = np.array([table(t, r.sample(45), rows) for _ in range(80)]); w = table(t, t.order(), rows); tot = tot + n; o = o + w
                full[b] = (full[b][0] + w, full[b][1] + n) if b in full else (w, n)
            a, q = zs(o, tot); O.append(o); e.append(a); z.append(q)
        s = show(search(z), O, e, z); s["r between halves"] = round(float(np.corrcoef(*[x[~np.isnan(z[0] + z[1])] for x in z])[0, 1]), 2)
        bz = {b: zs(*full[b]) for b in full}
        s["firm cells by block, observed/expected"] = {c.split()[0]: {b: f"{int(full[b][0][LAB.index(c.split()[0])])}/{bz[b][0][LAB.index(c.split()[0])]:.0f}" for b in full} for c in s["firm"]}
        s["whole table, ratio observed/expected"] = {u: {v: round(float((O[0] + O[1])[i * NC + j] / (e[0] + e[1])[i * NC + j]), 2) for j, v in enumerate(C)} for i, u in enumerate(C)}
        out[f"{name} along lines"] = s; print(name, "ALONG", *[f"\n   {k}: {v}" for k, v in s.items()], flush=True)
        ho = {str(x.meta.get("Q")) + str(x.meta.get("B")): int(h) for x, h in zip(t.lines, half)}
        src = [Line(x.page, x.para, y.words, x.start, x.end, x.meta, x.clean) for x, y in zip(voynich(), generated("v12"))] if name == "v12" else voynich(name)
        for lag in (1, 2, 3):
            O2, e2, z2, N = starts(src, ho, lag=lag); s = show(search(z2), O2, e2, z2); c = [LAB.index(k) for k in ("q>sh", "sh>q")]
            oo, nn = O2.sum(0), N.sum(0); s["q>sh, sh>q both halves: obs, exp, z"] = [[int(oo[k]), round(float(nn[:, k].mean()), 1), round(float((oo[k] - nn[:, k].mean()) / nn[:, k].std()), 1), [round(float(z2[h][k]), 1) for h in (0, 1)]] for k in c]
            ee, zz = zs(oo, nn); g = np.where(np.isnan(zz), 0, np.abs(zz)); s["largest cells, all sheets"] = [f"{LAB[k]} {int(oo[k])}/{ee[k]:.0f} z {zz[k]:.1f}" for k in np.argsort(-g)[:6]]
            out[f"{name} down the page, distance {lag}"] = s; print(name, "DOWN lag", lag, *[f"\n   {k}: {v}" for k, v in s.items()], flush=True)
    save("r3_breaks_map", json.loads(json.dumps(out, default=float)))


GROUP = np.array([0, 0, 1, 2, 3, 3, 3, 2, 3, 3])


def planted(t, b, rng):
    s = object.__new__(E.Text); s.__dict__.update(t.__dict__); o = t.order()
    for k in np.nonzero(t.clean & (t.n > 3))[0]:
        rest = list(range(1, t.n[k] - 1)); new = [0]
        while rest:
            w = np.exp(b * (GROUP[t.F[k, rest]] == (GROUP[t.F[k, new[-1]]] + 1) % 4)); new.append(rest.pop(rng.choice(len(rest), p=w / w.sum())))
        o[k, 1:t.n[k] - 1] = new[1:]
    for a in ("F", "L", "F2", "L2"): setattr(s, a, np.take_along_axis(getattr(t, a), o, 1))
    return s


def do_cycle():
    out = {}; base = text("ZL"); rng = np.random.default_rng(8)
    for name in ("ZL", "IT", "v12", "cycle .5", "cycle 1"):
        t = planted(base, float(name.split()[1]), rng) if name.startswith("cycle") else base if name == "ZL" else text(name)
        obs, nul = {k: 0 for k in range(2, 6)}, {k: 0 for k in range(2, 6)}
        for b in E.BLOCK:
            rows = t.block == b; r = Rule(t, rows, rng, [("L", "F"), ("F", "F")])
            S = [r.sample(45) for _ in range(60)]
            for k in obs:
                obs[k] = obs[k] + table(t, t.order(), rows, k); nul[k] = nul[k] + np.array([table(t, o, rows, k) for o in S])
        res = {}
        for k in obs:
            n = nul[k]; e = n.mean(0); sd = np.sqrt(np.maximum(n.var(0, ddof=1), .25 * e) + 1e-9); ok = e >= 5
            X = lambda c: float((((c - e) / sd)[ok] ** 2).mean()); D = lambda c: float((c - e)[::NC + 1].sum() / e.sum() * 100)
            xs, ds = np.array([X(c) for c in n]), np.array([D(c) for c in n]); z = (obs[k] - e) / sd; top = np.argsort(-np.abs(np.where(ok, z, 0)))[:3]
            res[k] = {"X": round(X(obs[k]), 2), "X null mean, sd": [round(float(xs.mean()), 2), round(float(xs.std()), 2)], "X z": round(float((X(obs[k]) - xs.mean()) / xs.std()), 1), "same class % and z": [round(D(obs[k]), 2), round(float((D(obs[k]) - ds.mean()) / ds.std()), 1)],
                      "same class by class (sh, q, ch, o)": [f"{C[c]} {int(obs[k][c * NC + c])}/{e[c * NC + c]:.0f}" for c in (1, 2, 0, 3)], "largest": [f"{LAB[c]} {int(obs[k][c])}/{e[c]:.0f} z {z[c]:.1f}" for c in top]}
        out[name] = res; print(name, *[f"\n   distance {k}: {v}" for k, v in res.items()], flush=True)
    save("r3_breaks_cycle", json.loads(json.dumps(out, default=float)))


if __name__ == "__main__":
    do_map(["v12", "ZL", "IT"]) if sys.argv[1] == "map" else do_cycle()
