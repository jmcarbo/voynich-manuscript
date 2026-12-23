"""Advocate-for-meaning check 5: the test the panel did not run, which could close the edge-cipher escape.

crypt1 regresses the touching glyphs out of BOTH neighbours, so it cannot see dependence between the
two FIRST glyphs, or the two LAST glyphs, of neighbouring tokens. If a message rides on token edges
(r1_review_meaning_wordpick), consecutive edge glyphs form a letter chain, and
  CMI_F = I(first(w+1) ; first(w) | last(w))     (letters 2i, 2i+2 given 2i+1: a trigram effect)
  CMI_L = I(last(w+1) ; last(w) | first(w+1))
are clearly > 0. Under a pure boundary habit, p(w, w') ~ p(w) p(w') g(last(w), first(w')),
both are 0. Null: within each page, the left tokens are permuted among pairs that share the
conditioning glyph, which keeps the touching coupling and every token. Reported in millibits,
observed minus null mean, with z over 30 nulls. Interior pairs of clean lines only.
Run: python -m investigation.r1_review_meaning_edgechain
"""
import re
from collections import defaultdict

import numpy as np

from investigation import r1_crypt_lib as lib
from investigation.common import natural_text, save, voynich, generated
from investigation.r1_review_meaning_inertia import inertia
from investigation.r1_review_meaning_wordpick import wordpick

U = re.compile(r"c[tkpf]h|[cs]h|.")


def cmi(x, y, z):
    """Plug-in I(x;y|z) in bits for integer arrays."""
    out = 0.0
    for v in np.unique(z):
        m = z == v
        n = m.sum()
        if n < 2:
            continue
        xs, ys = x[m], y[m]
        t = np.zeros((xs.max() + 1, ys.max() + 1)); np.add.at(t, (xs, ys), 1)
        p = t / n; e = p.sum(1, keepdims=True) * p.sum(0); k = p > 0
        out += n / len(z) * float((p[k] * np.log2(p[k] / e[k])).sum())
    return out


def edge_pairs(lines):
    rows = []
    for x in lines:
        if x.clean and len(x.words) > 3:
            g = [U.findall(w) for w in x.words[1:-1]]
            rows += [(x.page, a[0], a[-1], b[0], b[-1]) for a, b in zip(g, g[1:]) if a and b]
    return rows


def test(lines, reps=30, seed=1):
    rng = np.random.default_rng(seed)
    rows = edge_pairs(lines)
    ids = lambda col: np.unique([r[col] for r in rows], return_inverse=True)[1]
    page, F0, L0, F1, L1 = ids(0), ids(1), ids(2), ids(3), ids(4)
    out = {"pairs": len(rows)}
    for name, x, y, z in (("CMI_F", F0, F1, L0), ("CMI_L", L1, L0, F1), ("MI_touch", L0, F1, np.zeros_like(L0))):
        obs = cmi(x, y, z)
        grp = page * (z.max() + 1) + z
        null = []
        for _ in range(reps):
            p = np.arange(len(x))
            for g in np.unique(grp):
                idx = np.nonzero(grp == g)[0]
                p[idx] = rng.permutation(idx)
            null.append(cmi(x[p], y, z))
        null = np.array(null)
        out[name] = [round(1000 * (obs - null.mean()), 1), round(float((obs - null.mean()) / null.std(ddof=1)), 1)]
    return out


if __name__ == "__main__":
    res = {}
    items = [("ZL", lambda: voynich("ZL")), ("IT", lambda: voynich("IT")),
             ("ZL B", lambda: voynich("ZL", L="B")), ("ZL A", lambda: voynich("ZL", L="A")),
             ("E3s:it_dante", lambda: wordpick(natural_text("it_dante"), True)[0]),
             ("E3si0.1:la_pliny", lambda: inertia(natural_text("la_pliny"), 0.1)[0]),
             ("naibbe:la_pliny", lambda: lib.mask_like(lib.corpus("naibbe:la_pliny"))),
             ("v12", lambda: generated("v12")), ("v13", lambda: generated("v13")),
             ("timm1", lambda: lib.corpus("timm1")), ("euphonic:la_pliny", lambda: lib.mask_like(lib.corpus("euphonic:la_pliny"))),
             ("it_dante (plain words)", lambda: lib.corpus("it_dante"))]
    for name, f in items:
        try:
            res[name] = test(f())
        except Exception as e:  # missing optional corpus
            res[name] = {"error": str(e)[:80]}
        print(f"{name:24s}", res[name], flush=True)
    save("r1_review_meaning_edgechain", res)
