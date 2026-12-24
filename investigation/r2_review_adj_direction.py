"""Adjudicator check: direction of the 'q>sh' cell in r2_edge_pattern. Raw counts of (first glyph of word i,
first glyph of word i+1) on the exact slots r2_edge_lib uses, plus the table orientation r2_edge_pattern uses.
Run: python -m investigation.r2_review_adj_direction"""
import numpy as np
from investigation import r2_edge_lib as E
from investigation.common import voynich

for ed in ("ZL", "IT"):
    t = E.Text(voynich(ed))
    r, x, y, z = E.triple(t, "F")            # x = F[word i], y = F[word i+1]
    lab = t.Fn + ["*"]
    q, sh = lab.index("q"), lab.index("sh")
    n = lambda a, b: int(((x == a) & (y == b)).sum())
    print(ed, "pairs", len(x), " word i=q, word i+1=sh:", n(q, sh), "  word i=sh, word i+1=q:", n(sh, q))
    c = np.zeros((E.NF + 1, E.NF + 1)); np.add.at(c, (y, x), 1)   # exactly as r2_edge_pattern.table
    print("   r2_edge_pattern cell labelled 'q>sh' = c[q, sh] =", int(c[q, sh]), "; labelled 'sh>q' = c[sh, q] =", int(c[sh, q]))
    # raw words check, independent of the library
    cnt = {"q sh": 0, "sh q": 0}
    for ln in voynich(ed):
        if not ln.clean or len(ln.words) < 4: continue
        w = ln.words
        for i in range(1, len(w) - 2):
            a, b = w[i], w[i + 1]
            if a.startswith("q") and b.startswith("sh"): cnt["q sh"] += 1
            if a.startswith("sh") and b.startswith("q"): cnt["sh q"] += 1
    print("   raw words, all hands, interior pairs:", cnt)
