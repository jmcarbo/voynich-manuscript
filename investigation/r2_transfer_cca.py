"""S3 of the 'transfer' crux: why did held-out CCA give 0 at 350 features and 0.10 at 80, and does what it learns transfer?

Round 1's statistic (sum of 8 held-out canonical correlations between neighbours; ridge .02; page, place in line,
last two glyphs of w and first two of w' regressed out) at 40, 80, 160 and 350 features, but trained and scored on
whole units:  hand = learnt on the first leaves of all but one fifth of a hand's sheets, scored on the second leaves
of that fifth (and the other way round);  cross = learnt on one hand, scored on another (all six directions).
Null: the re-orderings of r2_transfer_order (N2), 12 draws, each re-trained and re-scored the same way.
Also D: the product estimator of r2_transfer_order on the same feature lists. It fits nothing, so if D is clearly
positive at 350 where CCA is 0, the 0 was lost power, not absence.

PREDICTIONS. (a) On message controls CCA falls or stalls from 80 to 350 features although D stays positive.
(b) One-key ciphers: 'cross' of the same order as 'hand'. (c) moods, v12, timm: both about 0 over the null.
DECISION RULE. The dispute is settled as 'power' if, in the manuscript, D has z > 3 at 80 and at 350 while CCA at
350 is within 2 sd of its null and at least one message control shows the same pattern.
OUTCOME. (a) failed for Naibbe (CCA still 0.11-0.21 at 350), held for the edge cipher (D z 22, CCA z 1.9 at 350). ZL and IT
follow the edge cipher: D z 10-21 at every count, CCA z < 2 at every count. CCA also cannot see links into the first two
glyphs of w' by design, since it regresses them out, and that is where most of the manuscript's table lies (r2_transfer_where).
Usage: python -m investigation.r2_transfer_cca corpus ...
"""
import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from investigation import r1_crypt_lib as lib
from investigation.common import save
from investigation.r2_transfer_lib import BLOCK, G, Text
from investigation.r2_transfer_order import orders, setup, sizes, table

OUT = Path(__file__).parent / "results" / "r2_transfer_cca.json"
TOPS = (40, 80, 160, 350)


def blocks(T, q):
    """Residual feature matrices per hand; page, place and touching glyphs out."""
    w = T.w if q is None else [T.w[i] for i in q]; F = (T.F if q is None else T.F[q]) > 0; out = []
    a = T.a[(T.i[T.a] > 0) & (T.r[T.a] > 1)]
    for b in range(len(BLOCK)):
        k = a[T.block[a] == b]; D = lib.dummies
        base = [D(T.page[k]), D(np.minimum(T.i[k], 6)), D(np.minimum(T.r[k], 7))]
        X = lib.residual(sp.csr_matrix(F[k].astype(float)), sp.hstack(base + [D([G(w[i])[-2:] for i in k], 3)]).tocsr())
        Y = lib.residual(sp.csr_matrix(F[k + 1].astype(float)), sp.hstack(base + [D([G(w[i + 1])[:2] for i in k], 3)]).tocsr())
        s = T.sheet[k]; out.append((X, Y, T.leaf[k], (np.searchsorted(np.unique(s), s)) % 5))
    return out


def learn(x, y, K=8, ridge=.02):
    n = len(x)
    def root(M):
        v, U = np.linalg.eigh(M.T @ M / n); k = v > 1e-9
        return U[:, k] / np.sqrt(v[k] + ridge * v.mean() + 1e-4)
    wx, wy = root(x), root(y); U, _, V = np.linalg.svd(wx.T @ (x.T @ y / n) @ wy, full_matrices=False)
    return wx @ U[:, :K], wy @ V[:K].T


def score(x, y, m):
    p, q = x @ m[0], y @ m[1]; return float(((p * q).sum(0) / (np.sqrt((p ** 2).sum(0) * (q ** 2).sum(0)) + 1e-12)).sum())


def cca(B, folds=5):
    h = c = nh = nc = 0
    for i, (X, Y, leaf, f) in enumerate(B):
        for l in (0, 1):
            for v in range(folds):
                tr, te = (leaf == l) & (f != v), (leaf != l) & (f == v)
                if te.sum() > 30: h += score(X[te], Y[te], learn(X[tr], Y[tr])) * te.sum(); nh += te.sum()
        m = learn(X, Y)
        for j, (X2, Y2, *_) in enumerate(B):
            if j != i: c += score(X2, Y2, m) * len(X2); nc += len(X2)
    return np.array([h / nh, c / nc])


def run(name, B=12, tops=TOPS):
    rng = np.random.default_rng(1); T = Text(name); setup(T); Q, _ = orders(T, "N2", 30, rng); row = {}
    for top in tops:
        T.features(top); setup(T); mask = np.ones((len(T.names),) * 2, np.float32)
        touch_l = np.array([f[0] in ("s", "s2") for f in T.names]); touch_r = np.array([f[0] in ("p", "p2") for f in T.names])
        m = np.outer(touch_l, touch_r); mask[m | m.T] = 0  # cells of touching glyphs dropped, as in S2
        M = np.mean([table(T, q, mask) for q in Q], 0); k = len(Q) / (len(Q) - 1)
        o = sizes(T, table(T, None, mask) - M); z = [sizes(T, (table(T, q, mask) - M) * k) for q in Q]; r = {"features": len(T.names)}
        for p in ("all", "anti"):
            for l in ("hand", "cross"): r[f"D {p} {l}"] = [round(1000 * o[p][l], 1), round((o[p][l] - np.mean([x[p][l] for x in z])) / np.std([x[p][l] for x in z], ddof=1), 1)]
        ob = cca(blocks(T, None)); nu = np.array([cca(blocks(T, q)) for q in Q[:B]])
        for i, l in enumerate(("hand", "cross")): r[f"CCA {l}"] = [round(float(ob[i] - nu[:, i].mean()), 3), round(float((ob[i] - nu[:, i].mean()) / nu[:, i].std(ddof=1)), 1), round(float(ob[i]), 3)]
        row[str(top)] = r
    return row


if __name__ == "__main__":
    for n in sys.argv[1:]:
        data = json.loads(OUT.read_text()) if OUT.exists() else {}
        data[n] = run(n); save("r2_transfer_cca", data)
        for t, r in data[n].items(): print(f"{n:20s} top{t:4s}", " ".join(f"{k}: {v[0]:7.3f}({v[1]:4.1f})" for k, v in r.items() if k != "features"), flush=True)
