"""Follow-up to r2_transfer_order (exploratory: written AFTER the manuscript scored in the 'stable order' zone there).

Two ways that result could be an artefact or a smaller thing than word order:
  N4  N3 + place in line for ALL nine word features, in 24 places (first / last three slots and four stretches of the
      middle). A trend along the line in any feature (say, plainer words towards the end) makes 'a before b' differ
      from 'b before a' without any link between neighbours. N1-N3 held place only for first glyph, last glyph, length.
  N5  N4 + links between the NON-touching edges: first-first, last-last, first-last glyph of the two words.
PREDICTION: trend -> hand, cross and anti fall to z < 2 at N4 in the manuscript, not in Naibbe. Edge habit or edge
channel -> they survive N4 and fall at N5. Links between word bodies -> they survive N5.
Also: which families carry the table. share[f][g] = contribution of left family f, right family g to 'hand' + 'cross'
products under N4, and z over the null draws; top cells = forward minus reversed excess that agrees in B2 and B3.
Usage: python -m investigation.r2_transfer_where corpus ...
"""
import json
import sys
from pathlib import Path

import numpy as np

from investigation import r2_transfer_order as O
from investigation.common import save
from investigation.r1_ling_tokens import edit1
from investigation.r2_transfer_lib import BLOCK, G, Text, families

OUT = Path(__file__).parent / "results" / "r2_transfer_where.json"
GROUP = {"word": ("w",), "first2": (0, 1), "last2": (-1, -2), "inside": (2, -3, "mid"), "len": ("len",)}
code = lambda v: np.unique(np.array([str(x) for x in v]), return_inverse=True)[1]


class Gibbs(O.Gibbs):
    def __init__(self, T, b, null, rng, fit=60, gain=.6):
        k = T.fit == b; self.rng, self.at = rng, np.nonzero(k)[0]
        types, t = np.unique(np.array(T.w)[k], return_inverse=True); V = self.V = len(types); self.types = types
        self.row, self.col = np.unique(T.line[k], return_inverse=True)[1], T.i[k]
        self.len = np.bincount(self.row); self.S = np.full((len(self.len), self.len.max() + 1), V); self.S[self.row, self.col] = t
        g = [G(w) for w in types]; fam = list(zip(*families_of(types, T)))
        self.pairs = [(code([x[-2:] for x in g]), code([x[:2] for x in g]))]
        if null == "N5":
            f, l = code([x[0] for x in g]), code([x[-1] for x in g]); self.pairs += [(f, f), (l, l), (f, l)]
        self.kinds = [code(v) for v in fam]
        n, i = self.len[self.row], self.col; s, e = np.minimum(i, 3), np.minimum(n - 1 - i, 3)
        rel = np.clip(4 * (i - 3) // np.maximum(n - 6, 1), 0, 3)
        self.pc = np.zeros(self.S.shape, int); self.pc[self.row, self.col] = np.where((s == 3) & (e == 3), 16 + rel, s * 4 + e); self.P = 24
        E = edit1([str(w) for w in types]); near = np.zeros((V, V), bool); near[E[:, 0], E[:, 1]] = near[E[:, 1], E[:, 0]] = True
        self.like = [np.eye(V, dtype=bool), near] + [v[:, None] == v[None] for v in self.kinds[1:]]
        par = [np.zeros_like(x) for x in self.count(self.S)]; obs = self.count(self.S); K = len(self.pairs)
        for r in range(fit):
            self.build(par); self.step(150 if r == 0 else 30); exp = [np.zeros_like(x) for x in obs]
            for _ in range(4):
                self.step(12)
                for x, y in zip(exp, self.count(self.S)): x += y / 4
            a = gain if r < fit * .6 else gain / 3
            for q in range(len(par)):
                c = 1 if q < K else 2; damp = 1 if q < K else .5  # overlapping place terms: smaller steps
                par[q] += a * damp * np.log((obs[q] + c) / (exp[q] + c))
        self.build(par); self.step(300); self.misfit = float(np.abs(obs[0] - np.mean([(self.step(15), self.count(self.S)[0])[1] for _ in range(20)], 0)).sum() / obs[0].sum())

    def count(self, S):
        a, b = S[:, :-1], S[:, 1:]; k = b < self.V; a, b = a[k], b[k]; t, pc = S[self.row, self.col], self.pc[self.row, self.col]
        tab = lambda x, y, m: np.bincount(x * m + y, minlength=(x.max() + 1) * m)
        out = [np.bincount(l[a] * (f.max() + 1) + f[b], minlength=(l.max() + 1) * (f.max() + 1)).astype(float) for l, f in self.pairs]
        out += [np.bincount(x[t] * self.P + pc, minlength=(x.max() + 1) * self.P).astype(float) for x in self.kinds]
        return out + [np.array([M[a, b].sum() for M in self.like], float)]

    def build(self, par):
        U = np.zeros((self.V + 1, self.V + 1), np.float32); K = len(self.pairs)
        for (l, f), J in zip(self.pairs, par): U[:-1, :-1] += J.reshape(l.max() + 1, -1)[l[:, None], f[None]].astype(np.float32)
        for c, M in zip(par[-1], self.like): U[:-1, :-1] += np.float32(c) * M
        Q = np.zeros((self.V + 1, self.P), np.float32)
        for x, p in zip(self.kinds, par[K:-1]): Q[:-1] += p.reshape(-1, self.P)[x]
        self.U, self.Q = U, Q


def families_of(types, T):
    known = {f[1] for f in T.names if f[0] == "w"}
    for w, v in zip(types, families(list(types))):
        yield (("w", w if w in known else "*"), *v[1:])


def orders(T, null, B, rng, thin=30):
    out = np.empty((B, T.n), int)
    for b in range(2 * len(BLOCK)):
        g = Gibbs(T, b, null, rng); some = {t: i for i, t in zip(g.at, np.array(T.w)[g.at])}; rep = np.array([some[t] for t in g.types])
        for d in range(B): g.step(thin); out[d, g.at] = rep[g.S[g.row, g.col]]
    return out


def shares(T, D, sel):
    """Contribution of family groups to the summed products of unlike units."""
    fam = np.array([next(k for k, v in GROUP.items() if f[0] in v) for f in T.names]); W = (T.sel[sel] / T.den[sel]); out = {}
    for x in GROUP:
        for y in GROUP:
            U = D[:, fam == x][:, :, fam == y].reshape(len(D), -1); out[f"{x}>{y}"] = float(((U @ U.T) * W).sum() * 1000)
    return out


def run(name, B=50, nulls=("N4", "N5")):
    rng = np.random.default_rng(2); T = Text(name); mask = O.setup(T); row = {}; Ob = O.table(T, None, mask); eo = O.exact(T, None)
    for null in nulls:
        Q = orders(T, null, B, rng); M = np.mean([O.table(T, q, mask) for q in Q], 0, dtype=np.float32); nul, sh, ex = [], [], []
        for q in Q:
            D = (O.table(T, q, mask) - M) * (B / (B - 1)); nul.append(O.sizes(T, D)); sh.append({s: shares(T, D, s) for s in ("hand", "cross")}); ex.append(O.exact(T, q))
        z = lambda v, x: [round(float(v), 2), round(float((v - np.mean(x)) / max(np.std(x, ddof=1), 1e-9)), 1)]
        o = O.sizes(T, Ob - M); r = {p: {k: z(1000 * v, [1000 * x[p][k] for x in nul]) for k, v in o[p].items()} for p in o}
        r |= {k: [round(float(v / np.mean([x[k] for x in ex])), 3), z(v, [x[k] for x in ex])[1]] for k, v in eo.items()}
        r["shares"] = {s: {k: z(v, [x[s][k] for x in sh]) for k, v in shares(T, Ob - M, s).items()} for s in ("hand", "cross")}
        if null == "N4":
            tot = [(Ob - M)[T.ub == b].sum(0) for b in range(3)]; nd = [(M[T.ub == b]).sum(0) for b in range(3)]; n = [sum(len(k) for k, u in zip(T.by, T.ub) if u == b) for b in range(3)]
            A = [(t - t.T) / m for t, m in zip(tot, n)]; S = [(t + t.T) / m for t, m in zip(tot, n)]
            for nm, X in (("anti", A), ("sym", S)):
                P = np.triu(np.where(np.sign(X[1]) == np.sign(X[2]), X[1] * X[2], 0)); top = np.dstack(np.unravel_index(np.argsort(-P.ravel())[:14], P.shape))[0]
                sc = [T.F[:, j].max() for j in range(len(T.names))]
                cnt = lambda t, i, j: round(float(t[i, j] / sc[i] / sc[j]))
                r["top " + nm] = [dict(a=str(T.names[i]), b=str(T.names[j]), **{f"{bl} a>b,b>a obs/exp": [cnt(tot[u] + nd[u], i, j), cnt(nd[u], i, j), cnt(tot[u] + nd[u], j, i), cnt(nd[u], j, i)] for u, bl in enumerate(BLOCK)}) for i, j in top]
        row[null] = r
    return row


if __name__ == "__main__":
    for n in sys.argv[1:]:
        data = json.loads(OUT.read_text()) if OUT.exists() else {}; data[n] = run(n); save("r2_transfer_where", data); f = lambda x: f"{x[0]:7.1f}({x[1]:5.1f})"
        for u in data[n]:
            r = data[n][u]; print(f"{n:18s} {u} all sheet/hand/cross", *[f(r["all"][k]) for k in O.LEVELS], "| anti", *[f(r["anti"][k]) for k in ("hand", "cross")], "| pairs fwd", *[r["fwd " + k] for k in ("hand", "cross")], "rev", *[r["rev " + k] for k in ("hand", "cross")])
            for s in ("hand", "cross"): print("    ", s, {k: v for k, v in sorted(r["shares"][s].items(), key=lambda x: -abs(x[1][1]))[:9]}, flush=True)
