"""What is the surviving first-to-first residual made of? (follow-up to r2_edge_residual)

Counts of (first glyph, next first glyph) in the text against rule_null with the wide rule. Reported:
  top cells           observed, expected, z, per block
  concentration       share of the residual (sum of squared z minus 1) held by the 3 and 10 largest cells
  transfer            correlation of the residual z matrices between blocks, and between two halves of the
                      sheets inside a block
PREDICTION, written before the run: a message under one key spreads over many cells (top 3 cells hold no
more than in E3) and transfers between halves; a habit sits in a few cells. Descriptive for the manuscript:
which cells was not predicted. Run: python -m investigation.r2_edge_pattern [names]
"""
import sys

import numpy as np

from investigation import r2_edge_lib as E
from investigation.common import save
from investigation.r2_edge_residual import corpus

REPS = 60


def table(t, order, rows):
    r, x, y, _ = E.triple(t, "F", order, rows)
    c = np.zeros((E.NF + 1, E.NF + 1))
    np.add.at(c, (x, y), 1)  # row = first glyph of word i, column = first glyph of word i+1
    return c


def zmat(t, orders, rows):
    o = table(t, None, rows)
    n = np.array([table(t, k, rows) for k in orders])
    e = n.mean(0)
    return o, e, np.where(e >= 5, (o - e) / np.sqrt(np.maximum(n.var(0, ddof=1), 0.3 * e) + 1e-9), 0)


if __name__ == "__main__":
    res = {}
    for name in sys.argv[1:] or ["ZL", "IT", "v13", "E3:la_pliny"]:
        t = E.Text(corpus(name))
        orders = E.rule_null(t, np.random.default_rng(5), REPS, True)
        half, r, zs = E.sheet_half(t), {}, {}
        for b in list(E.BLOCK) + ["all"]:
            rows = np.ones(len(t.n), bool) if b == "all" else t.block == b
            o, e, z = zmat(t, orders, rows)
            zs[b] = z
            ex = np.where(e >= 5, z**2 - 1, 0)
            top = np.argsort(-np.abs(z).ravel())[:12]
            lab = t.Fn + ["*"]
            s = np.sort(ex.ravel())[::-1]
            r[b] = {"top": [f"{lab[k // len(z)]}>{lab[k % len(z)]} {int(o.flat[k])}/{e.flat[k]:.0f} z{z.flat[k]:.1f}" for k in top],
                    "share3": round(float(s[:3].sum() / ex.sum()), 2), "share10": round(float(s[:10].sum() / ex.sum()), 2),
                    "sum": round(float(ex.sum()), 0)}
            if b != "all":
                a, c = (zmat(t, orders, rows & (half == h))[2] for h in (0, 1))
                k = (a != 0) & (c != 0)
                r[b]["half_r"] = round(float(np.corrcoef(a[k], c[k])[0, 1]), 2)
        for a, b in (("A1", "B2"), ("A1", "B3"), ("B2", "B3")):
            k = (zs[a] != 0) & (zs[b] != 0)
            r[f"r_{a}_{b}"] = round(float(np.corrcoef(zs[a][k], zs[b][k])[0, 1]), 2)
        res[name] = r
        print("==", name)
        for k, v in r.items():
            print("  ", k, v, flush=True)
    save("r2_edge_pattern", res)
