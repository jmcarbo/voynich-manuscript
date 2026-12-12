"""Exploratory comparison of the first circular records on twelve zodiac panels."""

import re
from collections import Counter
from fractions import Fraction
from itertools import chain, combinations, pairwise

from corpus import DATA, SOURCES, segments, verified

PANELS = (
    "f70v2",
    "f70v1",
    "f71r",
    "f71v",
    "f72r1",
    "f72r2",
    "f72r3",
    "f72v3",
    "f72v2",
    "f72v1",
    "f73r",
    "f73v",
)
TAURUS = ("f71v", "f72r1")
ARIES = ("f70v1", "f71r")
WORD = "okeodaly"


def read(text):
    counts = Counter()
    first = {}
    for line in text.splitlines():
        m = re.fullmatch(r"<([^.>]+)\.([^,>]+),([^>]+)>\s*(.*)", line)
        if not m:
            continue
        page, _, tag, raw = m.groups()
        parts, _ = segments(raw)
        words = list(chain.from_iterable(parts))
        counts.update(words)
        if page in PANELS and tag[1] == "C":
            first.setdefault(page, set(words))
    return counts, first


def synthetic(records):
    first = {}
    for row in records:
        # In these panels the layout's "other" slots correspond to C records.
        if row["folio"] in PANELS and row["line_type"] == "other":
            first.setdefault(row["folio"], set(row["tokens"]))
    return first


def score(vocab, p, q):
    return Fraction(len(vocab[p] & vocab[q]), len(vocab[p] | vocab[q]))


def split_signs(vocab, pairs=(ARIES, TAURUS)):
    observed = sum(score(vocab, *pair) for pair in pairs)
    scores = [
        score(vocab, *a) + score(vocab, *b)
        for a, b in combinations(pairwise(vocab), 2)
        if set(a).isdisjoint(b)
    ]
    return {"possible": len(scores), "at_least": sum(s >= observed for s in scores)}


def summarize(vocab, left, right):
    observed = score(vocab, left, right)
    return {
        "common": len(vocab[left] & vocab[right]),
        "union": len(vocab[left] | vocab[right]),
        "at_least": sum(
            score(vocab, p, q) >= observed for p, q in combinations(vocab, 2)
        ),
        "adjacent_at_least": sum(
            score(vocab, p, q) >= observed for p, q in pairwise(vocab)
        ),
    }


def comparisons(vocab):
    ordered = {p: vocab[p] for p in PANELS}
    return {
        "both_signs": split_signs(ordered),
        "Taurus": summarize(ordered, *TAURUS),
        "Aries": summarize(ordered, *ARIES),
    }


def observed():
    (z, a), (i, b) = [read(verified(DATA / name)) for name in SOURCES]
    joint = {p: a[p] & b[p] for p in PANELS}
    words = joint[TAURUS[0]] & joint[TAURUS[1]]
    return {
        "whole_file_counts_ZL_IT": {w: [z[w], i[w]] for w in sorted(words)},
        "consensus": comparisons(joint),
        "without_candidate": comparisons({p: v - {WORD} for p, v in joint.items()}),
        "ZL": comparisons(a),
        "IT": comparisons(b),
    }
