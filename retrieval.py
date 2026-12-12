"""Enumerate exact word links from fragment label records to herbal page IDs."""

import json
import re
from itertools import chain

from corpus import DATA, SOURCES, parse, segments, verified

# Previously examined visual proposals, in inventory order within each tier.
ANCHORS = {
    "f89v2.6": (54, "f48v"),
    "f89v2.28": (61, "f48r"),
    "f102r2.21": (212, "f18v"),
    "f102r2.22": (213, "f23r"),
    "f102v1.17": (240, "f19r"),
    "f99r.23": (83, "f43v"),
    "f100v.1": (131, "f3v"),
    "f100v.3": (133, "f13v"),
}


def index(text):
    meta, rows = parse(text)
    prose = {}
    for row in rows:
        if meta[row.page]["I"] == "H" and row.words:
            prose.setdefault(row.page, set()).update(row.words)
    records = re.findall(r"^<([^.>]+)\.([^,>]+),.Lf>[ \t]*(.*)$", text, re.MULTILINE)
    labels = {}
    sheets = {}
    hits = {}
    for page, locus, raw in records:
        key = page + "." + locus
        parts, _ = segments(raw)
        words = list(chain.from_iterable(parts))
        if not words:
            continue
        if key in labels:
            raise ValueError(f"duplicate label {key}")
        labels[key] = words
        sheets[key] = meta[page]["Q"] + meta[page]["B"]
        hits[key] = sorted(p for p, v in prose.items() if not v.isdisjoint(words))
    return {
        "raw": len(records),
        "herbal_pages": len(prose),
        "pages": sorted(prose),
        "words": labels,
        "sheets": sheets,
        "hits": hits,
    }


def profile(hits):
    """Eligible, no target, exactly one, more than one."""
    return [
        len(hits),
        sum(not v for v in hits.values()),
        sum(len(v) == 1 for v in hits.values()),
        sum(len(v) > 1 for v in hits.values()),
    ]


def matrix(data, pairs):
    if not set(pairs.values()).issubset(data["pages"]):
        raise ValueError("unavailable herbal target")
    return [[int(p in data["hits"][k]) for p in pairs.values()] for k in pairs]


def compare(a, b):
    if a["pages"] != b["pages"]:
        raise ValueError("candidate universes differ")
    x, y = a["hits"], b["hits"]
    keys = sorted(x.keys() & y.keys())
    both = {k: sorted(set(x[k]) & set(y[k])) for k in keys}
    same = {k: v for k, v in both.items() if a["words"][k] == b["words"][k]}
    return {
        "counts": profile(both),
        "same_words": profile(same),
        "neither": sum(not x[k] and not y[k] for k in keys),
        "singletons": {k: x[k][0] for k in keys if x[k] == y[k] and len(x[k]) == 1},
    }


def study():
    editions = {n[:2]: index(verified(DATA / n)) for n in SOURCES}
    pairs = {k: p for k, (_, p) in ANCHORS.items()}
    for d in editions.values():
        d["counts"] = profile(d["hits"])
        d["matrix"] = matrix(d, pairs)
        d["alt_matrix"] = matrix(
            d, {("f89v2.5" if k == "f89v2.6" else k): p for k, p in pairs.items()}
        )
    return {
        "anchors": ANCHORS,
        "editions": editions,
        "joint": compare(editions["ZL"], editions["IT"]),
    }


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
