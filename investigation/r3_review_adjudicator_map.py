"""Round 3 adjudicator, independent check of breaks-4: avoidances sh>ch, sh>l, q>gallows and the raised ch>gallows,
within clean lines, expected counts from P(next class | hand block, last glyph of the word, place bin of the word),
i.e. Rule 1 and place in line in the null. Split by odd/even sheet as a consistency check (not independent of discovery).
Run: python -m investigation.r3_review_adjudicator_map
"""
from collections import Counter, defaultdict

from investigation.common import voynich, save
from investigation.r3_review_adjudicator_breaks import cls

CELLS = [("sh", "q"), ("sh", "ch"), ("sh", "l"), ("q", "gal"), ("ch", "gal"), ("ch", "q")]


def run(ed):
    L = [x for x in voynich(ed) if x.clean]
    sheets = sorted({f"{x.meta.get('Q')}{x.meta.get('B')}" for x in L}); half = {s: i % 2 for i, s in enumerate(sheets)}
    out = {}
    for h in (None, 0, 1):
        n_s = defaultdict(Counter); y_s = defaultdict(Counter)
        for x in L:
            if h is not None and half[f"{x.meta.get('Q')}{x.meta.get('B')}"] != h:
                continue
            for i, (a, b) in enumerate(zip(x.words, x.words[1:])):
                s = (x.meta.get("L"), x.meta.get("H"), a[-1], min(i, 3))
                n_s[s][cls(a)] += 1; y_s[s][(cls(a), cls(b))] += 1
        res = {}
        for p, q in CELLS:
            o = sum(y[(p, q)] for y in y_s.values())
            e = 0.0
            for s in n_s:
                tot = sum(n_s[s].values())
                nxt = sum(v for (u, w), v in y_s[s].items() if w == q)
                e += n_s[s][p] * nxt / tot
            res[f"{p}>{q}"] = f"{o}/{e:.0f} ({o / e:.2f})"
        out["all sheets" if h is None else f"sheet half {h}"] = res
    return out


if __name__ == "__main__":
    out = {ed: run(ed) for ed in ("ZL", "IT")}
    for ed, v in out.items():
        for k, r in v.items():
            print(ed, k, r)
    save("r3_review_adjudicator_map", out)
