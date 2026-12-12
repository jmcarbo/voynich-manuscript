"""Exploratory test of shared-enclosure imagery in quire 13. See grounding.md."""

import json
import re
from collections import Counter
from itertools import chain, permutations
from math import log1p, sqrt
from statistics import mean

from corpus import DATA, SOURCES, parse, segments, verified

# Two pre-existing ratings agreed on ten positives and five negatives.
# Include uncertain cases in the permutation geometry, never in the scores.
SHEETS = tuple(
    tuple(f"f{i}{side}" for i in (j, 159 - j) for side in "rv") for j in range(75, 80)
)
LABELS = {
    page: label
    for sheet, labels in zip(
        SHEETS,
        [
            (1, 1, 1, 1),
            (0, 0, 0, None),
            (0, 0, 1, 1),
            (1, 1, 1, 1),
            (None, None, None, None),
        ],
        strict=True,
    )
    for page, label in zip(sheet, labels, strict=True)
}


def assignments():
    blocks = [tuple(LABELS[p] for p in sheet) for sheet in SHEETS]
    for arrangement in set(permutations(blocks)):
        yield dict(
            zip(
                chain.from_iterable(SHEETS),
                chain.from_iterable(arrangement),
                strict=True,
            )
        )


def train(held, labels):
    return {p: y for p, y in labels.items() if y is not None and p not in held}


def windows(lines):
    n = len(lines) // 4
    if n == 0:
        raise ValueError("need four nonempty paragraph records")
    return Counter(chain.from_iterable(lines[:n])), Counter(
        chain.from_iterable(lines[-n:])
    )


def cosine(a, b):
    return sum(a[w] * b[w] for w in a.keys() & b.keys()) / sqrt(
        sum(x * x for x in a.values()) * sum(x * x for x in b.values())
    )


def difference(scores, labels):
    return mean(scores[p] for p, y in labels.items() if y) - mean(
        scores[p] for p, y in labels.items() if not y
    )


def contrast(query, vocab, training):
    return difference({p: cosine(query, vocab[p]) for p in training}, training)


def credit(score, label):
    if abs(score) < 1e-12:
        return 0.5
    return float((score > 0) == label)


def evaluate(texts):
    vocab = {p: Counter(chain.from_iterable(lines)) for p, lines in texts.items()}
    similarities = {
        p: {q: cosine(a, b) for q, b in vocab.items()} for p, a in vocab.items()
    }
    lengths = {p: log1p(doc.total()) for p, doc in vocab.items()}

    def classify(labels):
        ratings = []
        for sheet in SHEETS:
            training = train(sheet, labels)
            centers = [
                mean(lengths[p] for p, y in training.items() if y == c) for c in (0, 1)
            ]
            for p in sheet:
                y = labels[p]
                if y is None:
                    continue
                score = difference(similarities[p], training)
                size = abs(lengths[p] - centers[0]) - abs(lengths[p] - centers[1])
                ratings.append((y, credit(score, y), credit(size, y)))
        return [
            mean(mean(t[i] for t in ratings if t[0] == c) for c in (0, 1))
            for i in (1, 2)
        ]

    acc, baseline = classify(LABELS)
    null = [classify(assignment) for assignment in assignments()]
    result = {
        "vocabulary": round(acc, 6),
        "length": round(baseline, 6),
        "assignments": len(null),
        "tail_count": sum(a - b >= acc - baseline - 1e-12 for a, b in null),
    }
    for p in ("f82r", "f82v"):
        upper, lower = windows(texts[p])
        training = train(SHEETS[2], LABELS)
        u, l = [contrast(segment, vocab, training) for segment in (upper, lower)]
        result[p] = {
            "lines_per_window": len(texts[p]) // 4,
            "upper_words": upper.total(),
            "lower_words": lower.total(),
            "upper": round(u, 6),
            "lower": round(l, 6),
            "change": round(l - u, 6),
        }
    return result


def editions():
    for name in SOURCES:
        meta, rows = parse(verified(DATA / name))
        texts = {p: [] for p in LABELS}
        for i, sheet in enumerate(SHEETS, 1):
            if any((meta[p]["Q"], meta[p]["B"]) != ("M", str(i)) for p in sheet):
                raise ValueError("Unexpected pairing in " + name)
        for row in rows:
            if row.page in texts and row.words:
                texts[row.page].append(row.words)
        yield name[:2], texts


def generated(rows):
    texts = {p: [] for p in LABELS}
    for r in rows:
        if (
            r["folio"] in texts
            and r["line_type"] in ("start", "body", "end")
            and r["tokens"]
        ):
            texts[r["folio"]].append(r["tokens"])
    return texts


def plant_check(text):
    """Count eligible sheets and test known shelf words against all prose."""
    meta, rows = parse(text)
    counts = Counter(w for row in rows for w in row.words)
    sheets = set()
    captions = {}
    for page, locus, raw in re.findall(
        r"^<([^.>]+)\.([^,>]+),.Lf>[ \t]*(.*)$", text, re.MULTILINE
    ):
        sheets.add(meta[page]["Q"] + meta[page]["B"])
        if page == "f102r2" and locus in {"21", "22"}:
            parts, _ = segments(raw)
            (word,) = chain.from_iterable(parts)
            captions[locus] = word
    return {
        "sheets": sorted(sheets),
        "paragraph_hits": {captions[k]: counts[captions[k]] for k in ("21", "22")},
    }


def main():
    import rings
    from model import continuous, replay

    bath = {name: evaluate(texts) for name, texts in editions()}
    zodiac = rings.observed()
    for seed in [None, *range(20261202, 20261207)]:
        records = replay.generate() if seed is None else continuous.generate(seed)
        name = "V13" if seed is None else f"V12-{seed}"
        bath[name] = evaluate(generated(records))
        zodiac[name] = rings.comparisons(rings.synthetic(records))
    plants = {n[:2]: plant_check(verified(DATA / n)) for n in SOURCES}
    print(json.dumps({"basins": bath, "rings": zodiac, "plants": plants}, indent=2))


if __name__ == "__main__":
    main()
