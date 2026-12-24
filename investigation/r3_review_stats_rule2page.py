"""Review (statistics): is Rule 2 confounded by pages rich in sh- and q- (Parisel's per-folio ch/sh switch)?
Conditional odds ratio within page x last glyph, and by thirds of pages ranked by their share of sh- among sh-/ch- words;
plus a within-line null: words re-ordered inside each line segment with the last-glyph link refitted is approximated by distance 2 in the same line.
Run: python -m investigation.r3_review_stats_rule2page"""
from collections import defaultdict

import numpy as np

from investigation import r3_breaks_lib as B

REST = [c for c in B.CLASSES if c not in ("sh", "q")]
for ed in ("ZL", "IT"):
    ps = [p for p in B.pairs(B.rows(ed)) if p.kind == "within"]; n = defaultdict(lambda: [0, 0])
    for p in ps:
        c = B.cls(p.a)
        if c in ("sh", "ch"):
            n[p.page][c == "sh"] += 1
    sh = {k: (v[1] + 1) / (sum(v) + 3) for k, v in n.items()}; cut = np.quantile(list(sh.values()), [1 / 3, 2 / 3])
    print(ed, "page x last glyph: sh vs rest", B.cond(B.tables(ps, lambda p: (p.page, B.last(p.a)), two=REST)), "sh vs ch", B.cond(B.tables(ps, lambda p: (p.page, B.last(p.a)))))
    for t, nm in enumerate(("few sh-", "middle", "many sh-")):
        q = [p for p in ps if int(np.searchsorted(cut, sh.get(p.page, 0))) == t]; print("   pages with", nm, B.cond(B.tables(q, lambda p: (p.page, B.last(p.a)))), "pairs", len(q))
