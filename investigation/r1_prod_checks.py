"""Robustness checks for r1_prod_*: the qo- deficit after drawings, and neighbour likeness by variety.

Predictions, fixed before running.
  Fixed stream (N, C): the word after a drawing gap is an ordinary mid-line word, so
      qo- is as common there as in other mid-line words of the same page.
  Writer reacting to the drawing (S, G, or position-dependent spelling): it differs.
  Neighbour likeness: positive in every variety and for words of four or more signs
      if it is a property of the process, not of short common words.
Expected counts use each page's own mid-line rate. Interval: bootstrap over pages.
"""

from collections import defaultdict

import numpy as np

from investigation import common as c
from investigation.r1_prod_breaks import memory
from investigation.r1_prod_edges import segments


def qo_gap(segs, test=lambda w: w.startswith("qo")):
    rows = defaultdict(lambda: np.zeros(4))
    for a, b in zip(segs, segs[1:]):
        r = rows[a.page]
        if a.clean:
            r[2] += sum(map(test, a.words[1:-1])); r[3] += len(a.words[1:-1])
        if a.meta["edge"] == "gap" and b.page == a.page and a.clean and b.clean:
            r[0] += test(b.words[0]); r[1] += 1
    A = np.array([(r[0], r[1] * r[2] / r[3], r[1]) for r in rows.values() if r[1] and r[3]])
    rng = np.random.default_rng(1)
    w = rng.multinomial(len(A), np.ones(len(A)) / len(A), 2000) @ A
    return {"gaps": int(A[:, 2].sum()), "observed": int(A[:, 0].sum()), "expected": round(float(A[:, 1].sum()), 1), "ratio": round(float(A[:, 0].sum() / A[:, 1].sum()), 3),
            "ci": np.percentile(w[:, 0] / w[:, 1], [2.5, 97.5]).round(3).tolist(), "pages": len(A)}


def main():
    res = {}
    for ed in ("ZL", "IT"):
        s = segments(ed)
        for L in ("A", "B"):
            sub = [x for x in s if x.meta.get("L") == L]
            res[f"{ed}_{L}_qo_after_gap"] = qo_gap(sub)
            m = memory(sub, 200)
            res[f"{ed}_{L}_lag1"] = {"same_page": m["same_page"], "lag1": m["inside_lag1"]}
            long = [c.Line(x.page, x.para, [w if len(w) > 3 else f"#{i}" * 6 for i, w in enumerate(x.words)], x.start, x.end, x.meta, x.clean) for x in sub]
            m = memory(long, 200)
            res[f"{ed}_{L}_lag1_long_words"] = {"same_page": m["same_page"], "lag1": m["inside_lag1"]}
    f = segments("ZL")
    for n, common in (("la_macer_herbal", "e"), ("it_dante", "c"), ("en_culpeper_herbal", "t"), ("ar_avicenna", "ا")):
        seg = c.wrap(c.tokens(c.natural_text(n)), f)
        res[f"{n}_{common}_after_gap"] = qo_gap(seg, lambda w: w.startswith(common))
    for k, v in res.items():
        print(k, v)
    c.save("r1_prod_checks", res)


if __name__ == "__main__":
    main()
