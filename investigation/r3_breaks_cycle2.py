"""Three closing checks.

CYCLE, corrected null. The first run (r3_breaks_map cycle) found the leftover order equally large at distances 2 to 5
(X 2.3-2.6), with one-sided pairs such as sh..d above and d..sh below expectation at every distance. That is what a drift of
word starts along the line gives, not a cycle, and that null had no place effect. Here the null also holds how often each
class falls in each sixth of the line. PREDICTION: X falls to near 1 at every distance; the planted cycles stay detected.
GAPS. The pooled strengths at drawing gaps fell between carried and restarted. Split: Currier A hand 1 against B; with
and without the diagonal of R (likeness); the sh>q cell alone.
COLUMN. Could the line starts be a letter stream of their own (one letter per line, an acrostic)? Letters of five texts folded
onto ten classes of the manuscript's sizes (greedy balanced random foldings, 200 per text), one letter per line start:
same-class ratio at distances 1 and 2 and MI excess, against the manuscript's 0.60, 1.22 and 0.105 bits.
Run: python -m investigation.r3_breaks_cycle2
"""
import json
import re

import numpy as np

from investigation import r2_edge_lib as E
from investigation import r3_breaks_lib as B
from investigation import r3_breaks_map as M
from investigation.common import natural_text, save

C, NC, S6 = B.CLASSES, len(B.CLASSES), 6


class Placed(M.Rule):
    """Rule 1 + first-to-first table + class by sixth of the line."""

    TERMS = [("L", "F"), ("F", "F")]

    def __init__(self, t, rows, rng, rounds=12):
        self.H = np.zeros((S6, NC)); k = np.nonzero(rows & t.clean & (t.n > 3))[0]
        self.bin = np.minimum((np.arange(t.shape[1]) * S6) // np.maximum(t.n[k] - 1, 1)[:, None], S6 - 1); self.on = np.arange(t.shape[1]) < t.n[k][:, None]
        self.o6 = None; super().__init__(t, rows, rng, self.TERMS, rounds)

    def six(self, order):
        f = np.take_along_axis(self.t.F[self.rows], order, 1); return np.bincount((self.bin * NC + f)[self.on], minlength=S6 * NC).reshape(S6, NC).astype(float)

    def score(self, order):
        f = np.take_along_axis(self.t.F[self.rows], order, 1); return super().score(order) + (self.H[self.bin, f] * self.on).sum(1)

    def counts(self, order):
        c = self.six(order)
        if self.o6 is None: self.o6 = c; self.acc = np.zeros_like(c); self.k = 0
        else:
            self.acc += c; self.k += 1
            if self.k == 6:
                self.H += .7 * np.log((self.o6 + .5) / (self.acc / 6 + .5)); self.acc[:] = 0; self.k = 0
        return super().counts(order)


def cycle():
    out = {}; base = M.text("ZL"); rng = np.random.default_rng(8)
    for name in ("ZL", "IT", "v12", "cycle .5", "cycle 1"):
        t = M.planted(base, float(name.split()[1]), rng) if name.startswith("cycle") else base if name == "ZL" else M.text(name)
        obs, nul = {k: 0 for k in range(1, 6)}, {k: 0 for k in range(1, 6)}
        for b in E.BLOCK:
            rows = t.block == b; r = Placed(t, rows, rng); S = [r.sample(45) for _ in range(60)]
            for k in obs: obs[k] = obs[k] + M.table(t, t.order(), rows, k); nul[k] = nul[k] + np.array([M.table(t, o, rows, k) for o in S])
        res = {}
        for k in obs:
            n = nul[k]; e = n.mean(0); sd = np.sqrt(np.maximum(n.var(0, ddof=1), .25 * e) + 1e-9); ok = e >= 5
            X = lambda c: float((((c - e) / sd)[ok] ** 2).mean()); D = lambda c: float((c - e)[::NC + 1].sum() / e.sum() * 100)
            xs, ds = np.array([X(c) for c in n]), np.array([D(c) for c in n]); z = (obs[k] - e) / sd; top = np.argsort(-np.abs(np.where(ok, z, 0)))[:3]
            res[k] = {"X, null mean, z": [round(X(obs[k]), 2), round(float(xs.mean()), 2), round(float((X(obs[k]) - xs.mean()) / xs.std()), 1)], "same class %, z": [round(D(obs[k]), 2), round(float((D(obs[k]) - ds.mean()) / ds.std()), 1)],
                      "sh, q, ch, o returns": [f"{C[c]} {int(obs[k][c * NC + c])}/{e[c * NC + c]:.0f}" for c in (1, 2, 0, 3)], "largest": [f"{M.LAB[c]} {int(obs[k][c])}/{e[c]:.0f} z {z[c]:.1f}" for c in top]}
        out[name] = res; print(name, *[f"\n   distance {k}: {v}" for k, v in res.items()], flush=True)
    return out


def gaps():
    from investigation import r3_breaks_cross as X
    out = {}
    for ed in ("ZL", "IT"):
        F = X.Frame(B.rows(ed)); N = X.counts(F, F.f, F.l); G, R = X.ipf(N[0]); R0 = R.copy(); np.fill_diagonal(R0, 0)
        for kind in (1, 2):
            A = N[kind].sum(1); r = {}
            for nm, k in (("all", range(6)), ("A hand 1", [0]), ("B", [2, 3, 4])):
                Z = np.zeros_like(A); Z[list(k)] = A[list(k)]; r[nm] = {"pairs": int(Z.sum()), "Rule 1, table, se, se": [round(x, 2) for x in X.lam(Z, G, R)], "table without likeness, se": [round(X.lam(Z, G, R0)[i], 2) for i in (1, 3)], "sh>q only, se": [round(X.lam(Z, G, R, "sh>q")[i], 2) for i in (1, 3)]}
            out[f"{ed} {B.KINDS[kind]}"] = r; print(ed, B.KINDS[kind], *[f"\n   {k}: {v}" for k, v in r.items()], flush=True)
    return out


def column():
    size = np.array([57, 134, 353, 382, 446, 412, 319, 231, 72, 30], float); size /= size.sum(); rng = np.random.default_rng(4); out = {}
    for nm in ("la_pliny", "it_dante", "de_herbarium", "la_macer_herbal", "en_culpeper_herbal"):
        s = re.sub("[^a-z]", "", natural_text(nm).lower().replace("j", "i").replace("v", "u")); ab = sorted(set(s)); a = np.array([ab.index(x) for x in s[:200000]]); fq = np.bincount(a) / len(a); res = []
        for _ in range(200):
            fold = np.zeros(len(ab), int); room = size.copy()
            for x in np.argsort(-fq * np.exp(rng.normal(0, .5, len(ab)))):
                p = np.maximum(room, 1e-3); fold[x] = rng.choice(NC, p=p / p.sum()) if fq[x] < .02 else int(np.argmax(room + rng.normal(0, .03, NC))); room[fold[x]] -= fq[x]
            i = rng.integers(len(a) - 3000); z = fold[a[i:i + 2600]]; m = np.bincount(z, minlength=NC) / len(z); e = (m ** 2).sum()
            T = np.zeros((NC, NC)); np.add.at(T, (z[:-1], z[1:]), 1); P = T / T.sum(); mi = np.nansum(np.where(P > 0, P * np.log2(np.maximum(P, 1e-12) / np.maximum(P.sum(1, keepdims=True) * P.sum(0), 1e-12)), 0)) - 81 / (2 * len(z) * np.log(2))
            res.append(((z[1:] == z[:-1]).mean() / e, (z[2:] == z[:-2]).mean() / e, mi))
        q = np.percentile(res, [2.5, 50, 97.5], axis=0).round(2).T.tolist(); out[nm] = dict(zip(("same class distance 1 (ms 0.60)", "distance 2 (ms 1.22)", "MI bits (ms 0.105)"), q)); print(nm, out[nm], flush=True)
    return out


if __name__ == "__main__":
    save("r3_breaks_cycle2", json.loads(json.dumps({"column": column(), "gaps": gaps(), "cycle": cycle()}, default=float)))
