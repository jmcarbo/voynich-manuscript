"""Overlooked evidence class: does any Voynich word run on across a line break?

Scribes copying a text from an exemplar commonly split a word at the end of a line and finish it on the
next. A writer who composes each line as a unit never does. Nobody on the panel tested this; Rule 1
(y then qo) stopping at line breaks is related but different (it is about neighbours, not split words).

Statistic. For consecutive lines of one paragraph, x = last token of line i, y = first token of line i+1.
S = number of pairs whose concatenation x+y is an attested token type (seen at least once in the edition).
Null: permute the y's among the pairs of the same page (keeps line-end and line-start habits and page
vocabulary), 1000 draws. Excess E = S - null mean.
Calibration (positive control, same vocabulary): in the manuscript itself, at rate r of line pairs, cut the
next line's first token (>= 4 glyph characters) at a random interior point and move the head to the end of
line i. The detected excess per planted split gives the sensitivity d. Estimate r_hat = E / (d * pairs).
Negative control: natural texts poured by common.wrap (never split) must show E within the null.
Comparison: the same statistic for neighbours inside a line (uncertain spaces are expected there).

Prediction and decision rule, fixed before the manuscript's value was computed:
  continuous copying of an exemplar -> r_hat clearly above 0 (p_ge < .01) in each Currier variety;
  line-by-line composition (with or without message) -> E inside the null and the upper 95% bound of
  r_hat below 0.02 in both varieties and both editions. Anything else: undecided.
"""

import random
import re
from collections import Counter, defaultdict

from investigation.common import natural, save, voynich

R = 1000


def pairs_of(lines):
    out = []
    for a, b in zip(lines, lines[1:]):
        if a.para == b.para and a.page == b.page and a.clean and b.clean and a.words and b.words:
            out.append([a.page, a.words[-1], b.words[0]])
    return out


def score(pairs, vocab, rng):
    hit = lambda x, y: vocab[x + y] > 0
    obs = sum(hit(x, y) for _, x, y in pairs)
    by = defaultdict(list)
    for i, (p, _, _) in enumerate(pairs):
        by[p].append(i)
    null = []
    for _ in range(R):
        ys = [y for _, _, y in pairs]
        for idx in by.values():
            v = [ys[i] for i in idx]
            rng.shuffle(v)
            for i, y in zip(idx, v):
                ys[i] = y
        null.append(sum(hit(x, y) for (_, x, _), y in zip(pairs, ys)))
    m = sum(null) / R
    sd = (sum((v - m) ** 2 for v in null) / R) ** 0.5
    return {"pairs": len(pairs), "S": obs, "null_mean": round(m, 2), "null_sd": round(sd, 2),
            "E": round(obs - m, 2), "p_ge": round((1 + sum(v >= obs for v in null)) / (R + 1), 4)}


def plant(pairs, vocab, r, rng):
    out, n = [], 0
    for p, x, y in pairs:
        if rng.random() < r and len(y) >= 4 and vocab[y] >= 2:
            k = rng.randint(2, len(y) - 2)
            out.append([p, y[:k], y[k:]])
            n += 1
        else:
            out.append([p, x, y])
    return out, n


def inline(lines, vocab, rng):
    pr = [[x.page, a, b] for x in lines if x.clean for a, b in zip(x.words, x.words[1:])]
    rng.shuffle(pr)
    return score(pr[:4000], vocab, rng)


def main():
    rng = random.Random(11)
    res = {}
    for ed in ("ZL", "IT"):
        allv = Counter(w for x in voynich(ed) for w in x.words)
        for L in ("A", "B"):
            lines = voynich(ed, L=L)
            pr = pairs_of(lines)
            res[f"{ed}_{L}"] = {"manuscript": score(pr, allv, rng), "inline_neighbours": inline(lines, allv, rng)}
            cal = {}
            for r in (0.05, 0.10, 0.20):
                pl, n = plant(pr, allv, r, rng)
                s = score(pl, allv, rng)
                s["planted"] = n
                s["sensitivity"] = round(s["E"] / n, 3) if n else None
                cal[r] = s
            d = sum(c["E"] for c in cal.values() if c["planted"]) / sum(c["planted"] for c in cal.values())
            m = res[f"{ed}_{L}"]["manuscript"]
            res[f"{ed}_{L}"].update({"calibration": cal, "pooled_sensitivity": round(d, 3),
                                     "r_hat": round(m["E"] / (d * m["pairs"]), 4),
                                     "r_upper95": round((m["E"] + 1.96 * m["null_sd"]) / (d * m["pairs"]), 4)})
            print(ed, L, res[f"{ed}_{L}"]["manuscript"], "d", round(d, 3), "r_hat", res[f"{ed}_{L}"]["r_hat"], "up", res[f"{ed}_{L}"]["r_upper95"], flush=True)
    for name in ("la_vulgate_nt", "de_herbarium", "it_pittura"):
        lines = natural(name)[:3000]
        v = Counter(w for x in lines for w in x.words)
        pr = pairs_of(lines)
        neg = score(pr, v, rng)
        pl, n = plant(pr, v, 0.10, rng)
        pos = score(pl, v, rng)
        pos["planted"] = n
        res[f"control_{name}"] = {"no_split": neg, "split_10pc": pos}
        print(name, neg, pos, flush=True)
    save("r3_gaps_split", res)


if __name__ == "__main__":
    main()
