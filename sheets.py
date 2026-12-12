"""Exact conditional comparisons of vocabulary on conjoint leaves.

The null makes the assignment of higher-numbered partners to lower-numbered
leaves uniform within each stratum, independently across strata. It preserves
recto/verso, page lengths and every token. This is a reference model, not a
claim that the physical binding was randomized.
"""

import re
from bisect import bisect_left
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import permutations, product
from math import fsum, lcm, prod, sqrt


def _eligible(pages):
    by_sheet = defaultdict(dict)
    for page, (meta, words) in pages.items():
        by_sheet[meta["Q"], meta["B"]][page] = (meta, words)
    strata, excluded = defaultdict(list), {}
    for (q, b), faces in sorted(by_sheet.items()):
        label = f"{q}/{b}"
        leaves = sorted(
            {int(m[1]) for key in faces if (m := re.fullmatch(r"f(\d+)[rv]", key))}
        )
        tags = {tuple(meta.get(k, "?") for k in "ILH") for meta, _ in faces.values()}
        if len(leaves) != 2 or set(faces) != {f"f{i}{s}" for i in leaves for s in "rv"}:
            excluded[label] = "not two ordinary leaves with both sides"
        elif not all(words for _, words in faces.values()):
            excluded[label] = "side without prose"
        elif len(tags) != 1 or any(
            x in ("?", "@", "") for x in (q, b, *next(iter(tags)))
        ):
            excluded[label] = "mixed or unknown metadata"
        else:
            strata[(q, *tags.pop())].append((label, *leaves))
    for key in list(strata):
        if len(strata[key]) == 1:
            excluded[strata.pop(key)[0][0]] = "no alternative partner"
    return strata, excluded


def _scores(a, b):
    """Match probability is exact. Round the Bhattacharyya coefficient per edge."""
    denom = sum(a.values()) * sum(b.values())
    counts = [a[w] * b[w] for w in a.keys() & b.keys()]
    affinity = fsum(sqrt(c / denom) for c in counts)
    return Fraction(sum(counts), denom), Fraction(round(affinity * 10**9), 10**9)


def _summary(sums, n):
    """Each list starts with the observed pairing. Count all upper-tail ties."""
    obs = sum(row[0] for row in sums)
    mean = sum(sum(row) / len(row) for row in sums)
    # Use integer sums on a common scale. Enumerate partial totals for two
    # disjoint sets of strata, then count valid complements by binary search.
    scale = lcm(*(x.denominator for row in sums for x in row))
    rows = [[int(x * scale) for x in row] for row in sums]
    rows.sort(key=len, reverse=True)
    left = sorted(map(sum, product(*rows[::2])))
    right = map(sum, product(*rows[1::2]))
    threshold = int(obs * scale)
    count = sum(len(left) - bisect_left(left, threshold - y) for y in right)
    return {
        "observed": float(obs / n),
        "expected": float(mean / n),
        "excess": float((obs - mean) / n),
        "at_least": count,
        "p": count / prod(map(len, sums)),
    }


def analyze(pages):
    """Use one vote per eligible bifolium, including in the pooled comparison.

    pages maps IVTFF page IDs to (metadata, cleaned paragraph tokens).
    match is the probability that a token sampled uniformly on each leaf
    agrees exactly. affinity checks sensitivity to the weight of rare types.
    """
    strata, excluded = _eligible(pages)
    if not strata:
        raise ValueError("no stratum with alternative pairings")

    def vocabulary(i):
        return Counter(pages[f"f{i}r"][1] + pages[f"f{i}v"][1])

    details, totals = {}, {"match": [], "affinity": []}
    n = 0
    for key, pairs in sorted(strata.items()):
        k = len(pairs)
        n += k
        left = [vocabulary(i) for _, i, _ in pairs]
        right = [vocabulary(j) for _, _, j in pairs]
        matrix = [[_scores(a, b) for b in right] for a in left]
        # itertools emits the identity first and keeps distinct assignments
        # even when duplicate vocabularies induce identical scores.
        perms = list(permutations(range(k)))
        row = {"pairs": [list(p) for p in pairs], "assignments": len(perms)}
        for index, name in enumerate(totals):
            sums = [sum(matrix[i][j][index] for i, j in enumerate(p)) for p in perms]
            totals[name].append(sums)
            row[name] = _summary([sums], k)
        details["/".join(key)] = row
    return dict(
        pairs=n,
        excluded=excluded,
        strata=details,
        assignments=prod(row["assignments"] for row in details.values()),
        **{name: _summary(rows, n) for name, rows in totals.items()},
    )
