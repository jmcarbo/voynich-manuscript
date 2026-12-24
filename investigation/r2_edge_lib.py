"""Shared code for the r2_edge_* tests of the 'edge channel': each token reduced to the pair
(F, L) = first glyph, last glyph, kept in its line, page, sheet and hand block.

Text        padded arrays F, L (lines x slots) plus per-line page, block, sheet and clean flag
rule_null   a null text in which every line keeps exactly its own tokens, and tokens are exchangeable
            except for a fitted boundary rule G(last glyph, next first glyph). Sampled by Metropolis
            swaps of interior tokens; G is fitted so that the null reproduces the observed counts of
            touching pairs. Line composition (a line rich in ch- or qo-) and the boundary rule are thus
            both inside the null. With wide=True the rule may also read the last TWO glyphs or look at
            the first TWO glyphs of the next word.
cmi stats   F1 = I(F[i+1];F[i] | L[i]), L1 = I(L[i];L[i+1] | F[i+1]), T = I(L[i];F[i+1]), plug-in, mbit
"""
import re
from collections import Counter

import numpy as np

from investigation import r1_crypt_lib as lib
from investigation.common import voynich

BLOCK = {"A1": dict(L="A", H="1"), "B2": dict(L="B", H="2"), "B3": dict(L="B", H="3")}
NF, NL, N2 = 16, 8, 30  # kept classes; everything rarer is pooled in one further class


def index(values, top):
    order = [v for v, _ in Counter(values).most_common(top)]
    at = {v: i for i, v in enumerate(order)}
    return np.array([at.get(v, len(order)) for v in values]), order


class Text:
    """Lines of the three hand blocks, as padded arrays."""

    def __init__(self, lines, blocks=BLOCK):
        self.lines, self.block = [], []
        for x in lines:
            for b, where in blocks.items():
                if all(x.meta.get(k) == v for k, v in where.items()) and x.words:
                    self.lines.append(x)
                    self.block.append(b)
        self.block = np.array(self.block)
        self.n = np.array([len(x.words) for x in self.lines])
        self.clean = np.array([x.clean for x in self.lines])
        self.page = np.unique([x.page for x in self.lines], return_inverse=True)[1]
        self.sheet = np.unique([str(x.meta.get("Q")) + str(x.meta.get("B")) for x in self.lines], return_inverse=True)[1]
        self.shape = (len(self.lines), self.n.max())
        g = [lib.glyphs(w) or ("?",) for x in self.lines for w in x.words]
        self.mask = np.arange(self.shape[1]) < self.n[:, None]
        self.F, self.Fn = self.pad(index([w[0] for w in g], NF))
        self.L, self.Ln = self.pad(index([w[-1] for w in g], NL))
        self.F2, _ = self.pad(index([w[:2] for w in g], N2))
        self.L2, _ = self.pad(index([w[-2:] for w in g], N2))

    def pad(self, coded):
        out = np.full(self.shape, 0)
        out[self.mask] = coded[0]
        return out, coded[1]

    def order(self):
        return np.tile(np.arange(self.shape[1]), (self.shape[0], 1))

    def take(self, name, order):
        return np.take_along_axis(getattr(self, name), order, 1)


def from_codes(t, F, L):
    """A copy of t's frame carrying other class codes (used by the simulated ciphers)."""
    s = object.__new__(Text)
    s.__dict__.update({k: getattr(t, k) for k in ("lines", "block", "n", "clean", "page", "sheet", "shape", "mask")})
    s.F, s.L, s.F2, s.L2 = F, L, F, L
    return s


def slots(t, lag=1, rows=None):
    """(line, i) of interior pairs i, i+lag on clean lines of the chosen rows."""
    ok = t.clean & (t.n > 2 + lag)
    if rows is not None:
        ok &= rows
    j = np.arange(t.shape[1])
    r, c = np.nonzero(ok[:, None] & (j >= 1) & (j + lag <= t.n[:, None] - 2))
    return r, c


def mi(x, y, z):
    """Plug-in I(x;y|z) in millibits."""
    nx, ny, nz = x.max() + 1, y.max() + 1, z.max() + 1
    c = np.bincount((z * nx + x) * ny + y, minlength=nz * nx * ny).reshape(nz, nx, ny).astype(float)
    a, b, n = c.sum(2, keepdims=True), c.sum(1, keepdims=True), c.sum((1, 2), keepdims=True)
    k = c > 0
    return 1000 * float((c[k] * np.log2((c * n / np.maximum(a * b, 1))[k])).sum() / len(x))


def page_shuffle(group, rng):
    """Permutation inside groups."""
    a = np.argsort(group, kind="stable")
    b = np.lexsort((rng.random(len(group)), group))
    p = np.empty(len(group), int)
    p[a] = b
    return p


def triple(t, stat, order=None, rows=None, lag=1):
    order = t.order() if order is None else order
    F, L = t.take("F", order), t.take("L", order)
    r, i = slots(t, lag, rows)
    if stat == "F":
        return r, F[r, i], F[r, i + lag], L[r, i + lag - 1]
    if stat == "L":
        return r, L[r, i + lag], L[r, i], F[r, i + 1]
    return r, L[r, i], F[r, i + 1], np.zeros(len(r), int)


def page_excess(t, stat, rng, rows=None, lag=1, reps=20):
    """Round 1's statistic: observed minus the null that permutes the free member of the pair
    inside a page among pairs sharing the conditioning glyph. Returns (excess mbit, z)."""
    r, x, y, z = triple(t, stat, None, rows, lag)
    group = t.page[r] * 100 + z
    obs = mi(x, y, z)
    null = np.array([mi(x[page_shuffle(group, rng)], y, z) for _ in range(reps)])
    return obs - null.mean(), (obs - null.mean()) / null.std(ddof=1)


class Rule:
    """Boundary rule fitted to one block; samples texts with the lines' own tokens."""

    def __init__(self, t, rows, rng, wide=False, rounds=14, steps=60):
        self.t, self.rng = t, rng
        self.rows = np.nonzero(rows & t.clean & (t.n > 3))[0]
        self.terms = [("L", "F")] + ([("L2", "F"), ("L", "F2")] if wide else [])
        self.G = [np.zeros((getattr(t, a).max() + 1, getattr(t, b).max() + 1)) for a, b in self.terms]
        self.n, self.width = t.n[self.rows], t.shape[1]
        self.J = np.arange(self.width - 1) < (self.n - 1)[:, None]
        self.ord = np.tile(np.arange(self.width), (len(self.rows), 1))
        obs = self.counts(self.ord)
        self.run(200)
        for k in range(rounds):
            got = [np.zeros_like(g) for g in self.G]
            m = 6 if k < rounds - 4 else 15
            for _ in range(m):
                self.run(steps // 3)
                for g, c in zip(got, self.counts(self.ord)):
                    g += c / m
            for G, o, g in zip(self.G, obs, got):
                G += (0.9 if k < 8 else 0.5) * np.log((o + 0.5) / (g + 0.5))

    def codes(self, order):
        return [(np.take_along_axis(getattr(self.t, a)[self.rows], order, 1)[:, :-1],
                 np.take_along_axis(getattr(self.t, b)[self.rows], order, 1)[:, 1:]) for a, b in self.terms]

    def counts(self, order):
        out = []
        for G, (a, b) in zip(self.G, self.codes(order)):
            c = np.zeros_like(G)
            np.add.at(c, (a[self.J], b[self.J]), 1)
            out.append(c)
        return out

    def score(self, order):
        s = 0
        for G, (a, b) in zip(self.G, self.codes(order)):
            s = s + G[a, b] * self.J
        return s.sum(1)

    def run(self, steps):
        at, old = np.arange(len(self.rows)), self.score(self.ord)
        for _ in range(steps):
            a = 1 + (self.rng.random(len(at)) * (self.n - 2)).astype(int)
            b = 1 + (self.rng.random(len(at)) * (self.n - 2)).astype(int)
            new = self.ord.copy()
            new[at, a], new[at, b] = self.ord[at, b], self.ord[at, a]
            s = self.score(new)
            ok = np.log(self.rng.random(len(at)) + 1e-300) < s - old
            self.ord[ok], old = new[ok], np.where(ok, s, old)

    def sample(self, steps=60):
        """Full-size order array: identity outside this block's rows."""
        self.run(steps)
        out = self.t.order()
        out[self.rows] = self.ord
        return out


def rule_null(t, rng, reps, wide=False):
    """List of order arrays over the whole text, one rule per block."""
    rules = [Rule(t, t.block == b, rng, wide) for b in BLOCK]
    out = []
    for _ in range(reps):
        order = t.order()
        for q in rules:
            order[q.rows] = q.sample()[q.rows]
        out.append(order)
    return out


def by_block(t, f):
    """Mean of f(rows) over the hand blocks, weighted by interior pairs."""
    v, w = [], []
    for b in BLOCK:
        rows = t.block == b
        v.append(f(rows))
        w.append(len(slots(t, 1, rows)[0]))
    return np.average(np.array(v, float), axis=0, weights=w)


def sheet_half(t):
    """Fixed split of sheets into a tuning half (0) and a held-out half (1), by block, by size."""
    out = np.zeros(len(t.n), int)
    for b in BLOCK:
        load = [0, 0]
        ids = np.unique(t.sheet[t.block == b])
        size = {s: int(t.n[(t.sheet == s) & (t.block == b)].sum()) for s in ids}
        for s in sorted(ids, key=lambda s: -size[s]):
            h = int(load[1] < load[0])
            load[h] += size[s]
            out[(t.sheet == s) & (t.block == b)] = h
    return out
