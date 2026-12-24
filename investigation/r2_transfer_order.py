"""Is there ORDER between neighbouring words beyond their touching edges, and does its table transfer?

NULL (one for all statistics). Keep every line's own words, its first and its last word. Re-order the inner words
at random with probability proportional to  product h(last glyphs of w_i, first glyphs of w_i+1) x place(w_i),
with h and place fitted per hand so that expected junction counts and place-in-line counts equal the observed ones
(Metropolis swaps). Any likeness shared by a line, any page or sheet habit, and the edge rule are thus inside it.
  N1 junction = last 1 x first 1 glyph      N2 junction = last 2 x first 2 glyphs
  N3 = N2 + likeness of touching words (identical; one edit apart; same value in each of nine word features):
       a taste that drifts along the line, or copying a neighbour's look, is inside N3 as well.
STATISTICS, fixed in advance
  S1 exact pairs: ordered word pairs that occur in two different sheets of one hand, or in two hands, over the null;
     and the same pairs met in REVERSED order.
  S2 coarse table: one-hot of nine families (60 commonest words, length, middle glyph, 3 glyphs from each end),
     chi-square units. D[page] = observed minus expected table of neighbours (cells for touching glyphs dropped).
     Its squared size is estimated only from products of tables of different units, so noise averages to 0 whatever
     the number of features:  sheet = the two leaves of one sheet, hand = leaves of two different sheets of one
     hand, cross = two hands. The null is fitted separately on the first and on the second leaves of a hand, and
     products run only between the two, because one common fit forces the summed table towards 0 and biases products
     downwards (seen on control mood0.3: -142, z -3.7; none between hands). Unit 1000 x phi-square. Split exactly in sym (D+D')/2 and anti (D-D')/2, i.e. direction.
  S3 held-out canonical correlation: script r2_transfer_cca.py, same null.

PREDICTIONS (written before any run of this version; settings were chosen on controls only)
  P1 message under one key: S1 forward ratio > 1; S2 hand > 0 with cross about as large as hand; anti > 0.
  P2 fresh key per sheet: S2 'sheet' > 0, 'hand' near 0. Fresh key per hand: 'hand' > 0, 'cross' near 0.
  P3 mood shared by a line (mood*): all 0. Drifting taste (moodAR*): sym > 0 under N2, 0 under N3, anti 0.
  P4 timm, v12, v13: 0, or sym only.
DECISION RULE for the manuscript (opened once, after the controls)
  order beyond the edges: S2 total 'hand' z > 4 under N2 in ZL and IT.  Directional: anti 'hand' z > 3 under N2.
  More than likeness: total 'hand' z > 3 under N3.  Stable table: 'cross' z > 3 and cross/hand inside the range of
  the one-key controls.  'None seen': z < 2; the bound is then the weakest message control that is still seen.
CALIBRATION (31 controls run, manuscript still unopened). N2, total table, hand / cross:
  one-key ciphers without nulls (Naibbe x4, writer-smoothed Naibbe, edge cipher x2)  200-438 (z 4-11) / 161-376 (z 9-15)
  10% null words 192-201 (z 4.4) / 150-167 (z 7);  25%  42-157 (z 1-3.5) / 65-68 (z 3.3);  50%  0
  fresh key per hand 448 (z 6.5) / 47 (z 2.6);  fresh key per sheet -28 and 146 (z -1, 3.4) / 16-21 (z 1)
  running text 148-1487 / 28-636, but heavily abbreviated Latin only 37 (z 2.3) / 10 (z 2.0)
  message-free: moods, v12 below z 1.7 / 2.6; self-citation 94-149 (z 2-3) / 32-78 (z 1.4-3.5); v13 1988 / 905 (z > 30):
  a fixed table walked by counters has order and transfers perfectly WITHOUT a message. So order that transfers
  shows a stable procedure, not a message; its absence is what is informative.
FROZEN ZONES, read on ZL and IT:  'stable order' hand >= 190 and cross >= 140, both z > 4;
  'none' both z < 2;  anything between = weak (compatible with >= 25% nulls, re-keying by sheet, abbreviation or local copying).
Usage: python -m investigation.r2_transfer_order corpus ...   (appends to results/r2_transfer_order.json)
"""
import json
import sys
from pathlib import Path

import numpy as np

from investigation.common import save
from investigation.r1_ling_tokens import edit1
from investigation.r2_transfer_lib import BLOCK, G, Text

OUT = Path(__file__).parent / "results" / "r2_transfer_order.json"
LEVELS = ("sheet", "hand", "cross")
FAM = ("w", "len", "mid", 0, 1, 2, -3, -2, -1)


class Gibbs:
    """Random re-orderings of the inner words of the clean lines of one hand's first (or second) leaves."""

    def __init__(self, T, b, null, rng, fit=60, gain=.6):
        self.rng, k = rng, T.fit == b
        self.at = np.nonzero(k)[0]
        types, t = np.unique(np.array(T.w)[k], return_inverse=True); V = len(types); self.types = types
        line = np.unique(T.line[k], return_inverse=True)[1]; self.row, self.col = line, T.i[k]
        self.len = np.bincount(line); W = self.len.max() + 1
        self.S = np.full((len(self.len), W), V); self.S[self.row, self.col] = t  # V = padding
        j = 1 if null == "N1" else 2; code = lambda v: np.unique(np.array([str(x) for x in v]), return_inverse=True)[1]
        self.l, self.f = code([G(w)[-j:] for w in types]), code([G(w)[:j] for w in types])
        g = [G(w) for w in types]
        kinds = [code([x[0] for x in g]), code([x[-1] for x in g]), np.array([min(len(x), 9) for x in g])]
        e = np.minimum(self.len[self.row] - 1 - self.col, 3); s = np.minimum(self.col, 3)
        self.pc = np.zeros(self.S.shape, int); self.pc[self.row, self.col] = s * 4 + e
        self.like = []
        if null == "N3":
            E = edit1([str(w) for w in types]); near = np.zeros((V, V), bool); near[E[:, 0], E[:, 1]] = near[E[:, 1], E[:, 0]] = True
            self.like = [np.eye(V, dtype=bool), near]
            get = lambda x, i: x[i] if -len(x) <= i < len(x) else "_"
            for v in ([min(len(x), 9) for x in g], [x[len(x) // 2] for x in g], *([get(x, i) for x in g] for i in FAM[3:])):
                v = code(v); self.like.append(v[:, None] == v[None])
        J = np.zeros((self.l.max() + 1, self.f.max() + 1)); P = [np.zeros((x.max() + 1, 16)) for x in kinds]; m = np.zeros(len(self.like))
        obs = self.count(self.S, kinds)
        self.V = V
        for r in range(fit):
            self.energy(J, P, m, kinds); self.step(150 if r == 0 else 30)
            exp = [np.zeros_like(x) for x in obs]
            for _ in range(4):
                self.step(12)
                for x, y in zip(exp, self.count(self.S, kinds)): x += y / 4
            a = gain if r < fit * .6 else gain / 3
            J += a * np.log((obs[0] + 1) / (exp[0] + 1))
            for q in range(3): P[q] += a * np.log((obs[1 + q] + 2) / (exp[1 + q] + 2))
            m += a * np.log((obs[4] + 2) / (exp[4] + 2)) if len(m) else 0
        self.energy(J, P, m, kinds); self.step(300)
        exp = np.mean([(self.step(15), self.count(self.S, kinds)[0])[1] for _ in range(20)], 0)
        self.misfit = float(np.abs(obs[0] - exp).sum() / obs[0].sum())

    def count(self, S, kinds):
        a, b = S[:, :-1], S[:, 1:]; k = b < len(self.types); a, b = a[k], b[k]
        J = np.zeros((self.l.max() + 1, self.f.max() + 1)); np.add.at(J, (self.l[a], self.f[b]), 1)
        out = [J]; t = S[self.row, self.col]; pc = self.pc[self.row, self.col]
        for x in kinds:
            P = np.zeros((x.max() + 1, 16)); np.add.at(P, (x[t], pc), 1); out.append(P)
        return out + [np.array([M[a, b].sum() for M in self.like], float)]

    def energy(self, J, P, m, kinds):
        U = np.zeros((self.V + 1, self.V + 1), np.float32); U[:-1, :-1] = J[self.l[:, None], self.f[None]]
        for c, M in zip(m, self.like): U[:-1, :-1] += np.float32(c) * M
        self.U = U; Q = np.zeros((self.V + 1, 16), np.float32)
        for p, x in zip(P, kinds): Q[:-1] += p[x]
        self.Q = Q

    def step(self, n):
        S, U, Q, rng = self.S, self.U, self.Q, self.rng; ok = np.nonzero(self.len >= 4)[0]; m = self.len[ok] - 2
        for _ in range(n):
            a = 1 + (rng.random(len(ok)) * m).astype(int); b = 1 + (a - 1 + 1 + (rng.random(len(ok)) * (m - 1)).astype(int)) % m
            a, b = np.minimum(a, b), np.maximum(a, b); u, v = S[ok, a], S[ok, b]; adj = b == a + 1
            la, ra, lb, rb = S[ok, a - 1], S[ok, a + 1], S[ok, b - 1], S[ok, b + 1]
            old = U[la, u] + U[v, rb] + np.where(adj, U[u, v], U[u, ra] + U[lb, v])
            new = U[la, v] + U[u, rb] + np.where(adj, U[v, u], U[v, ra] + U[lb, u])
            pa, pb = self.pc[ok, a], self.pc[ok, b]
            d = new - old + Q[v, pa] + Q[u, pb] - Q[u, pa] - Q[v, pb]
            k = np.log(rng.random(len(ok))) < d
            S[ok[k], a[k]], S[ok[k], b[k]] = v[k], u[k]


def orders(T, null, B, rng, thin=30):
    """B re-ordered index arrays q: the word standing at slot x in this draw is a copy of token q[x]."""
    out = np.empty((B, T.n), int); mis = []
    for b in range(2 * len(BLOCK)):
        g = Gibbs(T, b, null, rng); mis.append(round(g.misfit, 3)); w = np.array(T.w)[g.at]
        some = {t: g.at[i] for i, t in enumerate(w)}; rep = np.array([some[t] for t in g.types])
        for d in range(B):
            g.step(thin); out[d, g.at] = rep[g.S[g.row, g.col]]
    return out, mis


def table(T, q, mask):
    """Neighbour table of every (sheet, leaf)."""
    X = T.F if q is None else T.F[q]; D = np.zeros((len(T.by), X.shape[1], X.shape[1]), np.float32)
    for p, k in enumerate(T.by):
        D[p] = X[k].T @ X[k + 1]
    return D * mask


def setup(T):
    a = np.arange(T.n - 1); a = a[T.line[a] == T.line[a + 1]]; T.a = a
    folio = np.repeat([int("".join(c for c in x.page.split("v")[0].split("r")[0] if c.isdigit())) for _, x in T.lines], T.len)
    low = {s: folio[T.sheet == s].min() for s in np.unique(T.sheet)}  # first leaf of the sheet
    T.leaf = (folio != np.array([low[s] for s in T.sheet])).astype(int)
    T.fit = T.block * 2 + T.leaf; unit = T.sheet * 2 + T.leaf; ids = np.unique(unit)
    T.by = [a[unit[a] == u] for u in ids]; T.unit = np.searchsorted(ids, unit)
    one = np.array([np.nonzero(unit == u)[0][0] for u in ids]); T.us, T.ub, T.ul = T.sheet[one], T.block[one], T.leaf[one]
    n = np.array([len(k) for k in T.by], float); T.t = np.unique(np.array(T.w), return_inverse=True)[1]
    first, second = T.ul[:, None] == 0, T.ul[None] == 1; ss, bb = T.us[:, None] == T.us[None], T.ub[:, None] == T.ub[None]
    T.sel = {"sheet": first & second & ss, "hand": first & second & bb & ~ss, "cross": T.ub[:, None] < T.ub[None]}
    for b in range(3): T.sel[f"hand {list(BLOCK)[b]}"] = T.sel["hand"] & (T.ub[:, None] == b)
    for b, c in ((0, 1), (0, 2), (1, 2)): T.sel[f"cross {list(BLOCK)[b]} {list(BLOCK)[c]}"] = (T.ub[:, None] == b) & (T.ub[None] == c)
    T.den = {k: float((np.outer(n, n) * v).sum()) for k, v in T.sel.items()}
    fam = [f[0] for f in T.names]; L = np.array([f in (-1, -2) for f in fam]); R = np.array([f in (0, 1) for f in fam])
    m = np.outer(L, R); return (~(m | m.T)).astype(np.float32)


def sizes(T, D):
    U = D.reshape(len(D), -1); f = U @ U.T; r = U @ D.transpose(0, 2, 1).reshape(len(D), -1).T
    return {p: {k: float((g * v).sum() / T.den[k]) for k, v in T.sel.items() if T.den[k]} for p, g in (("all", f), ("anti", (f - r) / 2), ("sym", (f + r) / 2))}


def exact(T, q):
    """Coincidences of ordered word pairs between different units, as is and with the second one reversed."""
    import scipy.sparse as sp
    t = T.t if q is None else T.t[q]; V = int(t.max()) + 1; x, y = t[T.a].astype(np.int64), t[T.a + 1]; k = x != y; u = T.unit[T.a][k]
    f, r = (x * V + y)[k], (y * V + x)[k]; ids = np.unique(np.r_[f, r]); M = lambda z: sp.csr_matrix((np.ones(len(z)), (u, np.searchsorted(ids, z))), shape=(len(T.by), len(ids)))
    F, B = M(f), M(r); F2, FB = (F @ F.T).toarray(), (F @ B.T).toarray()
    return {f"{n} {k}": float((g * T.sel[k]).sum()) for n, g in (("fwd", F2), ("rev", FB)) for k in LEVELS}


def run(name, nulls=("N1", "N2", "N3"), B=50, T=None):
    rng = np.random.default_rng(1); T = T or Text(name); mask = setup(T)
    row = {"pairs": np.bincount(T.block[T.a]).tolist(), "exact_obs": exact(T, None)}; O = table(T, None, mask)
    for null in nulls:
        Q, mis = orders(T, null, B, rng); M = np.zeros_like(O); ex = []
        for q in Q: M += table(T, q, mask) / B; ex.append(exact(T, q))
        nul = []
        for q in Q:
            D = table(T, q, mask); nul.append(sizes(T, (D - M) * (B / (B - 1))))
        obs = sizes(T, O - M); r = {"misfit": mis}
        for p in obs:
            r[p] = {k: [round(1000 * v, 2), round((v - np.mean([x[p][k] for x in nul])) / np.std([x[p][k] for x in nul], ddof=1), 1)] for k, v in obs[p].items()}
        for k, v in row["exact_obs"].items():
            z = [x[k] for x in ex]; r[k] = [round(v / max(np.mean(z), 1e-9), 3), round((v - np.mean(z)) / max(np.std(z, ddof=1), 1e-9), 1)]
        row[null] = r
    return row


def show(name, r):
    f = lambda c: " ".join(f"{x[0]:6.2f}({x[1]:5.1f})" for x in c)
    for n in ("N1", "N2", "N3"):
        if n in r:
            print(f"{name[:21]:21s} {n} sheet/hand/cross all " + f([r[n]["all"][k] for k in LEVELS]) + " | anti " + f([r[n]["anti"][k] for k in LEVELS])
                  + " | pairs fwd " + f([r[n]["fwd " + k] for k in LEVELS]) + " rev " + f([r[n]["rev " + k] for k in LEVELS]), flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        data = json.loads(OUT.read_text()) if OUT.exists() else {}
        data[n] = run(n); save("r2_transfer_order", data); show(n, data[n])
