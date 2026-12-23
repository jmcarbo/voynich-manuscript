"""Do texts whose lines really are units (verse, human gibberish) lose neighbour dependence at breaks?

r1_prod_edges compares the manuscript with prose poured into lines. A message set
out line by line (verse, list entries) is a fairer rival for N and C.
Predictions, fixed before running.
  Verse with a message: some loss at line ends, since syntax pauses there.
  Human gibberish (G): unknown in advance. Loss at breaks would show that people
      inventing words restart at each line, as the manuscript seems to.
  Manuscript: carry ratio about 0.04 (found earlier).
Also: are neighbours inside a line more alike (at most one edit apart) than words
drawn from the same page? Languages avoid repeating; copying (S) or habit (G) repeats.
"""

import re
from collections import defaultdict

import numpy as np

from investigation import common as c
from investigation.r1_prod_breaks import memory
from investigation.r1_prod_edges import as_segments, boundaries, carry, segments
from investigation.r1_prod_vertical import timm_native


def verse(name):
    """The poem's own lines, 30 to a pseudo-page, one paragraph a page."""
    text = c.natural_text(name)
    rows = [c.tokens(x) for x in text.splitlines()]
    rows = [r for r in rows if 3 <= len(r) <= 14]
    return as_segments([c.Line(f"p{i // 30}", i // 30, r, False, False, {"Q": str(i // 300), "L": None, "H": None}) for i, r in enumerate(rows)])


def volunteers():
    out = []
    for k, (n, rows) in enumerate(c.gibberish().items()):
        rows = [r for r in rows if r]
        if len(rows) >= 5 and np.median([len(r) for r in rows]) >= 4:
            out += [c.Line(n, k, r, False, False, {"Q": n, "L": None, "H": None}) for r in rows]
    return as_segments(out)


def main():
    res = {}
    f = segments("ZL")
    items = {"ZL": f, "IT": segments("IT"), "it_dante_verse": verse("it_dante"), "fi_kalevala_verse": verse("fi_kalevala"),
             "la_macer_verse": verse("la_macer_herbal"), "gibberish_own_lines": volunteers(), "timm_native": as_segments(timm_native()),
             "naibbe": c.wrap(c._generated("naibbe_pliny").split(), f)}
    for n, segs in items.items():
        k = carry(boundaries(segs))
        m = memory(segs)
        res[n] = {"interior": k["interior"], "break": k["break"], "break_ratio": k["break_ratio"], "lag1_excess": m.get("inside_lag1"), "same_page": m["same_page"],
                  "lag3_inside": m.get("inside_lag3"), "lag3_across_break": m.get("across_break_lag3"), "lag4_across_break": m.get("across_break_lag4")}
        print(n, res[n], flush=True)
    neg = []
    for n in c.natural_names():
        if n != "nah_nican":
            m = memory(c.wrap(c.tokens(c.natural_text(n)), f), 20)
            neg.append((n, round(m["inside_lag1"][0] / m["same_page"], 3)))
    res["natural_lag1_relative"] = dict(neg)
    print(res["natural_lag1_relative"])
    c.save("r1_prod_units", res)


if __name__ == "__main__":
    main()
