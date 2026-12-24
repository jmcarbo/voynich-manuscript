"""Edge-channel frontier with the message controls FITTED to the manuscript (follow-up to r2_edge_frontier,
whose beta grid was too coarse: many constructions failed on touching information T alone).

Same constructions as r2_edge_frontier (letter pairs -> first/last glyph classes, homophones, nulls, sheet keys,
page transposition), vectorised. For each construction the writer's boundary strength beta is set by bisection
so that T matches the manuscript's T on the TUNING half of the sheets. Then F1, F1s, L1, O1 are measured on the
tuning half; the best matching construction per family and language is re-measured on the HELD-OUT half with a
fresh seed. Match rule exactly as in r2_edge_frontier (3 sd or 25% above the manuscript; T within 25%), plus a
strict variant (1 sd; T within 10%) reported for sensitivity. 'none matched' means no construction in the family.
Families: single key in reading order; sheet keys; page transposition.
Extra diagnostic (added after r2_edge_frontier, so exploratory): D = F1s - F1. A key that changes by sheet
raises F1s above F1; a habit shared by all sheets does not. Manuscript values are reported beside it.
PREDICTION (before this run): single-key reading-order frontier between 2 and 4 bits per token in all languages.
Run: python -m investigation.r2_edge_fitted
"""
import itertools
from collections import Counter

import numpy as np

from investigation import r1_crypt_lib as lib
from investigation import r2_edge_lib as E
from investigation.common import natural_text, save, voynich
from investigation.r2_edge_frontier import H, excess, match, stats, taste

LANGS = ["la_pliny", "it_dante", "de_herbarium", "en_culpeper_herbal", "fi_kalevala"]
FOLDS = [(16, 8), (16, 4), (8, 8), (8, 4), (4, 4), (4, 2), (2, 2)]


class Coder:
    def __init__(self, t, text):
        self.t = t
        self.pF = np.bincount(t.F[t.mask], minlength=E.NF + 1)[:E.NF].astype(float)
        self.pL = np.bincount(t.L[t.mask], minlength=E.NL + 1)[:E.NL].astype(float)
        letters = lib.latin_letters(text)
        rank = {x: i for i, (x, _) in enumerate(Counter(letters).most_common())}
        self.letters = np.array([rank[x] for x in letters])
        self.sheet, self.page = np.repeat(t.sheet, t.n), np.repeat(t.page, t.n)
        self.start = np.zeros(int(t.mask.sum()), bool)
        self.start[np.r_[0, np.cumsum(t.n)[:-1]]] = True

    def classes(self, kF, kL, q, sheet, trans, seed):
        rng = np.random.default_rng(seed)
        n = len(self.start)
        null = rng.random(n) < q
        m = int((~null).sum())
        a = self.letters[:2 * m].reshape(-1, 2).copy()
        slot = np.nonzero(~null)[0]
        if trans:
            for p in np.unique(self.page[slot]):
                k = np.nonzero(self.page[slot] == p)[0]
                a[k] = a[rng.permutation(k)]
        key = np.tile(np.arange(64), (self.sheet.max() + 1, 1))
        if sheet:
            key = np.array([rng.permutation(64) for _ in range(self.sheet.max() + 1)])
        cF, cL = np.full(n, -1), np.full(n, -1)
        cF[slot] = key[self.sheet[slot], a[:, 0]] % kF
        cL[slot] = key[self.sheet[slot], a[:, 1]] % kL
        rate = (1 - null.mean()) * H(Counter(zip(cF[slot], cL[slot])))
        return cF, cL, rate, rng

    def write(self, cF, cL, kF, kL, beta, G, rng):
        n = len(cF)
        gL = np.arange(E.NL)
        WL = np.array([np.where((gL % kL == c) | (c == kL), self.pL, 0) for c in range(kL + 1)])
        L = draw(WL[np.where(cL < 0, kL, cL)], rng)
        prev = np.where(self.start, E.NL + 1, np.r_[0, L[:-1]])
        Gx = np.vstack([G[:, :E.NF], np.zeros((1, E.NF))])  # rows 0..NL (other), NL+1 line start
        gF = np.arange(E.NF)
        cls = np.array([(gF % kF == c) | (c == kF) for c in range(kF + 1)], float)
        W = cls[np.where(cF < 0, kF, cF)] * self.pF * np.exp(beta * Gx[prev])
        F = draw(W, rng)
        Fa, La = np.zeros(self.t.shape, int), np.zeros(self.t.shape, int)
        Fa[self.t.mask], La[self.t.mask] = F, L
        return E.from_codes(self.t, Fa, La)


def draw(W, rng):
    c = np.cumsum(W, 1)
    return (c < rng.random(len(c))[:, None] * c[:, -1:]).sum(1)


def fitted(coder, G, rows, target, rng, kF, kL, q, sheet, trans, seed=1):
    cF, cL, rate, r0 = coder.classes(kF, kL, q, sheet, trans, seed)
    T = lambda b: float(E.by_block(coder.t, lambda r: excess(coder.write(cF, cL, kF, kL, b, G, np.random.default_rng(seed)), "T", r & rows, rng, 4))[0])
    lo, hi = 0.0, 6.0
    if T(lo) >= target or T(hi) <= target:
        beta = lo if T(lo) >= target else hi
    else:
        for _ in range(7):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if T(mid) < target else (lo, mid)
        beta = (lo + hi) / 2
    return coder.write(cF, cL, kF, kL, beta, G, np.random.default_rng(seed)), rate, beta


def strict(s, ms):
    return match(s, ms) and all(s[k][0] <= ms[k][0] + ms[k][1] for k in ("F1", "F1s", "L1", "O1")) and abs(s["T"][0] - ms["T"][0]) <= 0.1 * ms["T"][0]


if __name__ == "__main__":
    rng = np.random.default_rng(2)
    t = E.Text(voynich("ZL"))
    half = E.sheet_half(t)
    rows = [half == 0, half == 1]
    G = taste(t, rows[0])
    ms = [stats(t, r, rng) for r in rows]
    msIT = [stats(E.Text(voynich("IT")), r, rng) for r in rows]
    res = {"ZL": ms, "IT": msIT}
    fam = {"single": [dict(kF=a, kL=b, q=q, sheet=False, trans=False) for (a, b), q in itertools.product(FOLDS, (0, 0.3, 0.6))],
           "sheet": [dict(kF=a, kL=b, q=q, sheet=True, trans=False) for (a, b), q in itertools.product(FOLDS, (0, 0.3))],
           "trans": [dict(kF=a, kL=b, q=0, sheet=False, trans=True) for a, b in FOLDS]}
    for lang in LANGS:
        coder = Coder(t, natural_text(lang))
        out = {}
        for f, grid in fam.items():
            rowsout = []
            for c in grid:
                ct, rate, beta = fitted(coder, G, rows[0], ms[0]["T"][0], rng, **c)
                s = stats(ct, rows[0], rng)
                rowsout.append({**c, "rate": round(rate, 2), "beta": round(beta, 2), "tune": s,
                                "match": match(s, ms[0]), "strict": strict(s, ms[0])})
            best = {}
            for rule in ("match", "strict"):
                ok = [r for r in rowsout if r[rule]]
                if ok:
                    b = dict(max(ok, key=lambda r: r["rate"]))
                    ct, _, _ = fitted(coder, G, rows[0], ms[0]["T"][0], rng, **{k: b[k] for k in ("kF", "kL", "q", "sheet", "trans")}, seed=9)
                    h = stats(ct, rows[1], rng)
                    b.update(held=h, held_match=match(h, ms[1]), held_strict=strict(h, ms[1]), held_match_IT=match(h, msIT[1]))
                    best[rule] = b
            out[f] = {"grid": rowsout, "best": best}
            for rule, b in best.items():
                print(f"{lang:20s} {f:6s} {rule:6s} rate {b['rate']} {b['kF']}/{b['kL']} q{b['q']} beta{b['beta']} "
                      f"tune {[b['tune'][k][0] for k in ('F1', 'F1s', 'L1', 'O1', 'T')]} held {[b['held'][k][0] for k in ('F1', 'F1s', 'L1', 'O1', 'T')]} "
                      f"held_match {b['held_match']} strict {b['held_strict']} IT {b['held_match_IT']}", flush=True)
            if not best:
                print(f"{lang:20s} {f:6s} none matched", flush=True)
        res[lang] = out
    print("ZL", ms, "\nIT", msIT)
    save("r2_edge_fitted", res)
