"""Reviewer check of crypt1 / ling-1 with a different statistic and an exact-style null.

Pairs (w, w') of interior tokens on clean lines, one hand and variety at a time; pairs at most one
edit apart are dropped. Sum of plug-in mutual information over 6 x 6 coarse features of w and w'
(common-word class, length, middle glyph and three glyph places away from the touching edge).
Null: w' is exchanged only with w' of other pairs on the SAME PAGE having the SAME FIRST TWO GLYPHS.
If neighbours interact only through (last two | first two) glyphs and page, excess = 0.
Reported per 1000 pairs-worth bits at lag 1, 2, 3 (lags 2, 3 show line-level likeness, not order),
with the share of pairs that the null can move. No fitting, no folds, no ridge.
"""
import sys
from collections import Counter

import numpy as np

from investigation import r1_crypt_lib as lib
from investigation.common import save
from investigation.r1_crypt_within_hand import BLOCK, block


def near(a, b):
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) <= 1
    if len(a) > len(b):
        a, b = b, a
    return any(b[:i] + b[i + 1:] == a for i in range(len(b)))


def code(v):
    return np.unique(np.array([str(x) for x in v]), return_inverse=True)[1]


def feats(ws, side, top):
    G = [lib.glyphs(w) for w in ws]
    get = lambda g, i: g[i] if -len(g) <= i < len(g) else "_"
    base = [code([w if w in top else "*" for w in ws]), code([min(len(g), 8) for g in G]), code([g[len(g) // 2] for g in G])]
    idx = (0, 1, -3) if side == "L" else (2, -2, -1)
    return base + [code([get(g, i) for g in G]) for i in idx]


def mi(a, b, ka, kb):
    t = np.bincount(a * kb + b, minlength=ka * kb).reshape(ka, kb).astype(float)
    n = t.sum(); r, c = t.sum(1), t.sum(0); i, j = np.nonzero(t); v = t[i, j]
    return (v / n * np.log2(v * n / (r[i] * c[j]))).sum()


def excess(lines, lag, edge, rng, B=60):
    top = {w for w, _ in Counter(w for x in lines for w in x.words).most_common(60)}
    P = [(a, b, p) for a, b, p, *_ in lib.pairs(lines, lag) if not near(a, b)]
    L, R, page = zip(*P)
    FL, FR = feats(L, "L", top), feats(R, "R", top)
    K = lambda f: int(f.max()) + 1
    g = code([p + "|" + "".join(lib.glyphs(w)[:edge]) for p, w in zip(page, R)])
    word = code(R)
    both = code(g.astype(np.int64) * (word.max() + 1) + word)
    movable = np.bincount(both)[both] < np.bincount(g)[g]
    stat = lambda q: sum(mi(a, b[q], K(a), K(b)) for a in FL for b in FR)
    order = np.argsort(g, kind="stable"); null = []
    for _ in range(B):
        q = np.empty(len(g), int); q[order] = np.lexsort((rng.random(len(g)), g)); null.append(stat(q))
    o = stat(np.arange(len(g)))
    return o - np.mean(null), np.std(null, ddof=1), movable.mean(), len(P)


if __name__ == "__main__":
    names = sys.argv[1:] or ["ZL", "IT", "naibbe_pliny", "naibbe:it_dante", "naibbe:de_luther_nt", "nulls0.25:it_dante", "codehom200:it_dante", "codehom50:it_dante",
                             "timm1", "timm102", "v12", "v13", "it_dante", "la_vulgate_nt", "la_pliny", "la_abbrev_pliny", "en_culpeper_herbal", "ar_avicenna", "tl_nt", "tr_nt", "zh_pinyin_matthew"]
    out = {}
    for n in names:
        rng = np.random.default_rng(3); row = {}
        for edge in (1, 2):
            for lag in (1, 3):
                r = [excess(block(n, w), lag, edge, rng) for w in BLOCK.values()]
                w = np.array([x[3] for x in r], float); w /= w.sum()
                e = sum(a * x[0] for a, x in zip(w, r)); s = np.sqrt(sum((a * x[1]) ** 2 for a, x in zip(w, r)))
                row[f"edge{edge} lag{lag}"] = dict(bits=round(float(e), 3), z=round(float(e / s), 1), movable=round(float(sum(a * x[2] for a, x in zip(w, r))), 2), blocks_z=[round(float(x[0] / x[1]), 1) for x in r])
        out[n] = row
        print(f"{n:22s}", " | ".join(f"{k}: {v['bits']:6.3f} z{v['z']:5.1f} mov{v['movable']:.2f} {v['blocks_z']}" for k, v in row.items()), flush=True)
    save("r1_review_stats_order", out)
