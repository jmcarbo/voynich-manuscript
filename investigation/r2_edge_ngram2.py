"""AMENDMENT to r2_edge_ngram, declared after its run. That test's null (tokens shuffled within lines)
failed its own calibration: ZLnull, the manuscript's own tokens re-ordered by a fitted boundary rule (true
higher-order structure 0), scored excess(4)+excess(5) = 48 (held) and 61 (swap) mbit, as much as ZL itself.
A strong first-order rule lowers the smoothing cost of high orders, so the shuffle excess is biased upward.

Amended statistic: beyond(n) = gain(n) of the text - mean gain(n) of 3 rule-null versions of the SAME text
(r2_edge_lib.rule_null: each line keeps its own tokens; order free except a boundary rule fitted to this text,
narrow = last glyph -> next first glyph, wide = also last two / first two glyphs). Same n-gram model, same
tuning/held-out halves, mbit per token. Orders 2-5 reported; order 3 is the F1/L1 effect of r2_edge_residual
(not counted again); orders 4+5 is the new quantity.
Validity: ZLnull and v12 must give beyond(4)+beyond(5) within 2 sd of 0 under the narrow rule.
DECISION (amended): higher-order structure beyond the boundary rule if beyond(4)+beyond(5) under the narrow rule
exceeds 3 sd on the held-out half, AND still exceeds 2 sd under the wide rule.
Run: python -m investigation.r2_edge_ngram2
"""
import sys

import numpy as np

from investigation import r2_edge_lib as E
from investigation.common import save, voynich
from investigation.r2_edge_frontier import taste
from investigation.r2_edge_ngram import build, gains

NAMES = ["ZLnull", "v12", "ZL", "IT", "v13", "timm1", "words:la_pliny", "words:it_dante",
         "cipher:la_pliny:16:8:1:0:0:0", "cipher:la_pliny:4:4:1.29:0:0:0", "cipher:it_dante:8:4:1.8:0:0:0",
         "cipher:de_herbarium:4:2:1.38:0:0:0", "cipher:la_pliny:8:8:1.52:0:0:1"]


def per_split(t, orders, a, b):
    half = E.sheet_half(t)
    obs, nul, w = [], [], []
    for blk in E.BLOCK:
        rows = t.block == blk
        tr, te = rows & (half == a), rows & (half == b)
        obs.append(gains(t, t.order(), tr, te)[0])
        nul.append(np.array([gains(t, o, tr, te)[0] for o in orders]))
        w.append(t.n[te].sum())
    w = np.array(w, float) / sum(w)
    d = sum(wi * (o - n.mean(0)) for wi, o, n in zip(w, obs, nul))
    sd = np.sqrt(sum(wi**2 * n.var(0, ddof=1) * (1 + 1 / len(n)) for wi, n in zip(w, nul)))
    s45 = np.array([sum(wi * (o[2] + o[3] - (n[:, 2] + n[:, 3]).mean()) for wi, o, n in zip(w, obs, nul))])
    sd45 = float(np.sqrt(sum(wi**2 * (n[:, 2] + n[:, 3]).var(ddof=1) * (1 + 1 / len(n)) for wi, n in zip(w, nul))))
    return {"beyond_o2_o5": [round(float(x), 1) for x in d], "sd": [round(float(x), 1) for x in sd],
            "o45": round(float(s45[0]), 1), "o45_sd": round(sd45, 1)}


if __name__ == "__main__":
    t0 = E.Text(voynich("ZL"))
    G = taste(t0, E.sheet_half(t0) == 0)
    res = {}
    for name in sys.argv[1:] or NAMES:
        t = build(name, t0, G)
        r = {}
        for rule, wide in (("narrow", False), ("wide", True)):
            orders = E.rule_null(t, np.random.default_rng(8), 3, wide)
            r[rule] = {"held": per_split(t, orders, 0, 1), "swap": per_split(t, orders, 1, 0)}
        res[name] = r
        f = lambda q: f"{q['beyond_o2_o5']} o45 {q['o45']}({q['o45_sd']})"
        print(f"{name:34s} narrow held {f(r['narrow']['held'])} swap o45 {r['narrow']['swap']['o45']} | wide held {f(r['wide']['held'])} swap o45 {r['wide']['swap']['o45']}", flush=True)
    save("r2_edge_ngram2", res)
