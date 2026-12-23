"""r1_review_stats_order with its two weak points closed.
 a  w' is exchanged only inside page x place in line (2nd, 3rd, inner, last but two, last but one) x first two glyphs.
 b  near-identical pairs (at most one edit) are left out AFTER each exchange, so observed and null get the same rule.
Three settings: near pairs kept / dropped; plus the 6 x 6 table of which features carry the excess.
Statistic at lag 1, and at lag 2 and 3 as the floor from likeness inside a line."""
import sys
from collections import Counter

import numpy as np

from investigation import r1_crypt_lib as lib
from investigation.common import save
from investigation.r1_crypt_within_hand import BLOCK, block
from investigation.r1_review_stats_order import code, feats, near

NAMES = ["wordclass", "length", "middle", "1st|3rd", "2nd|penult", "3rd-last|last"]


def mis(A, B, ka, kb, keep):
    A, B = A[:, keep], B[:, keep]; n = keep.sum(); out = np.zeros((len(A), len(B)))
    for i, a in enumerate(A):
        for j, b in enumerate(B):
            t = np.bincount(a * kb[j] + b, minlength=ka[i] * kb[j]).reshape(ka[i], kb[j]); r, c = t.sum(1), t.sum(0); x, y = np.nonzero(t); v = t[x, y]
            out[i, j] = (v / n * np.log2(v * n / (r[x] * c[y]))).sum()
    return out


def excess(lines, lag, edge, drop, rng, B=40, both=False):
    top = {w for w, _ in Counter(w for x in lines for w in x.words).most_common(60)}
    P = lib.pairs(lines, lag); L, R, page, i, k = zip(*P)
    FL, FR = np.array(feats(L, "L", top)), np.array(feats(R, "R", top)); ka, kb = FL.max(1) + 1, FR.max(1) + 1
    place = [str(min(a, 3)) + str(min(b, 3)) for a, b in zip(i, k)]
    g = code([p + "|" + q + "|" + "".join(lib.glyphs(w)[:edge]) for p, q, w in zip(page, place, R)])
    cache = {}
    def isnear(q):
        o = np.empty(len(L), bool)
        for a in range(len(L)):
            key = (L[a], R[q[a]]); o[a] = cache[key] if key in cache else cache.setdefault(key, near(*key))
        return o
    every = np.ones(len(L), bool); f = lambda q: mis(FL, FR[:, q], ka, kb, ~isnear(q) if drop else every)
    order = np.argsort(g, kind="stable"); null = []
    for _ in range(B):
        q = np.empty(len(g), int); q[order] = np.lexsort((rng.random(len(g)), g)); null.append(f(q))
    o, null = f(np.arange(len(g))), np.array(null); s = null.sum((1, 2)); word = code(R); b = code(g.astype(np.int64) * (word.max() + 1) + word)
    return o.sum() - s.mean(), s.std(ddof=1), (np.bincount(b)[b] < np.bincount(g)[g]).mean(), len(P), o - null.mean(0)


if __name__ == "__main__":
    names = sys.argv[1:] or ["ZL", "IT", "naibbe_pliny", "naibbe:it_dante", "naibbe:de_luther_nt", "nulls0.25:it_dante", "codehom200:it_dante", "timm1", "timm102", "v12", "it_dante", "la_pliny", "ar_avicenna", "tr_nt"]
    out = {}
    for n in names:
        rng = np.random.default_rng(4); row = {}; blocks = [block(n, w) for w in BLOCK.values()]
        for tag, lag, drop in (("lag1 kept", 1, False), ("lag1 near dropped", 1, True), ("lag2 near dropped", 2, True), ("lag3 near dropped", 3, True)):
            r = [excess(b, lag, 2, drop, rng) for b in blocks]; w = np.array([x[3] for x in r], float); w /= w.sum()
            e = sum(a * x[0] for a, x in zip(w, r)); s = np.sqrt(sum((a * x[1]) ** 2 for a, x in zip(w, r)))
            row[tag] = dict(bits=round(float(e), 3), z=round(float(e / s), 1), movable=round(float(sum(a * x[2] for a, x in zip(w, r))), 2), blocks=[round(float(x[0]), 3) for x in r], table=sum(a * x[4] for a, x in zip(w, r)).round(4).tolist())
        out[n] = row; print(f"{n:20s}", " | ".join(f"{k}: {v['bits']:6.3f} z{v['z']:5.1f} mov{v['movable']:.2f} {v['blocks']}" for k, v in row.items()), flush=True)
        if n in ("ZL", "IT", "naibbe:it_dante"): print(np.array(row["lag1 near dropped"]["table"]))
    save("r1_review_stats_order2", out)
