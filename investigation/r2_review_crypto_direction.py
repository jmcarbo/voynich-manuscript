"""Review: which direction is the edge-1 'q>sh' cell? r2_edge_pattern.table adds (y, x) where, by
r2_edge_lib.triple(t,'F'), x = first glyph of word i and y = first glyph of word i+1, so rows are the NEXT
word. Here: raw counts in reading order from the same Text and slots, both directions, per block."""
import numpy as np
from investigation import r2_edge_lib as E
from investigation.r2_edge_residual import corpus

for name in ("ZL", "IT"):
    t = E.Text(corpus(name)); lab = t.Fn + ["*"]; ix = {g: k for k, g in enumerate(lab)}
    for b in list(E.BLOCK) + ["all"]:
        rows = np.ones(len(t.n), bool) if b == "all" else t.block == b
        r, x, y, _ = E.triple(t, "F", None, rows)  # x: word i, y: word i+1
        q, sh = ix["q"], ix["sh"]
        print(name, b, "q then sh:", int(((x == q) & (y == sh)).sum()), " sh then q:", int(((x == sh) & (y == q)).sum()),
              " ch then q:", int(((x == ix["ch"]) & (y == q)).sum()), " q then ch:", int(((x == q) & (y == ix["ch"])).sum()))
    # spot check against raw words of the first lines
    F = t.take("F", t.order()); r, i = E.slots(t, 1, np.ones(len(t.n), bool))
    print(name, "first slot pair (word i, word i+1) first glyphs:", lab[F[r[0], i[0]]], lab[F[r[0], i[0] + 1]])
