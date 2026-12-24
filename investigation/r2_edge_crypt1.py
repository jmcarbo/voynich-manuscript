"""crypt1 at edge 1 for the frontier constructions of r2_edge_frontier, on realised words.

Each token's (first glyph, last glyph) from the construction is written as a manuscript word with that first
and last glyph, drawn with the manuscript's frequencies (free middle, as in round 1's word-pick cipher).
Lines keep the ZL frame and clean mask. Statistic: round 1's held-out canonical dependence inside blocks
A1, B2, B3 at edges 0, 1, 2, raw and minus one within-line shuffle (r1_review_meaning_wordpick.dep).
MATCH, fixed before the run: excess over line shuffle at edge 1 <= ZL value + 0.05 (round 1's spread
between settings is about 0.03-0.1, so this is lenient toward the cipher).
Run: python -m investigation.r2_edge_crypt1 name ...   (names as in r2_edge_ngram: cipher:lang:kF:kL:beta:q:sheet:trans)
"""
import sys
from collections import Counter, defaultdict

import numpy as np

from investigation import r1_crypt_lib as lib
from investigation import r2_edge_lib as E
from investigation.common import Line, save, voynich, words
from investigation.r1_review_meaning_wordpick import dep
from investigation.r2_edge_frontier import taste
from investigation.r2_edge_ngram import build


def realise(ct, t0, seed=3):
    rng = np.random.default_rng(seed)
    book = defaultdict(Counter)
    for w in words(voynich("ZL")):
        g = lib.glyphs(w)
        if len(g) >= 2:
            book[g[0], g[-1]][w] += 1
    out, k = [], 0
    for r, x in enumerate(t0.lines):
        ws = []
        for j in range(t0.n[r]):
            f, l = t0.Fn[ct.F[r, j]] if ct.F[r, j] < len(t0.Fn) else "o", t0.Ln[ct.L[r, j]] if ct.L[r, j] < len(t0.Ln) else "y"
            c = book.get((f, l)) or book[f, "y"]
            ws.append(rng.choice(list(c), p=np.array(list(c.values()), float) / sum(c.values())))
        out.append(Line(x.page, x.para, ws, x.start, x.end, x.meta, x.clean))
    return out


if __name__ == "__main__":
    t0 = E.Text(voynich("ZL"))
    G = taste(t0, E.sheet_half(t0) == 0)
    rng = np.random.default_rng(5)
    res = {"ZL": dep(t0.lines, rng)}
    print("ZL", res["ZL"], flush=True)
    for name in sys.argv[1:]:
        lines = realise(build(name, t0, G), t0)
        res[name] = dep(lines, rng) + [words(lines)[300:310]]
        print(name, res[name], flush=True)
    save("r2_edge_crypt1", res)
