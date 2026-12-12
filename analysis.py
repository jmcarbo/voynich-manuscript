"""Produce the paper's evidence from pinned editions and generator replays."""

import json
from collections import Counter, defaultdict
from itertools import pairwise
from math import comb, factorial, prod

import ordering
import sheets
from corpus import DATA, SOURCES, parse, verified
from model import tokenize_merged_glyphs


def cell(left, right):
    """Table order: both, y alone, qo alone, neither."""
    return 2 * int(not left.endswith("y")) + int(not right.startswith("qo"))


def line_summary(lines):
    counts = [0] * 4
    final = other = 0
    vocab = set()
    for words in lines:
        vocab.update(words)
        final += words[-1].endswith("m")
        for a, b in pairwise(words):
            counts[cell(a, b)] += 1
            other += a.endswith("m")
    return {
        "lines": len(lines),
        "tokens": sum(counts) + len(lines),
        "types": len(vocab),
        "final_m": final,
        "other_m": other,
        "within": counts,
    }


def positional(rows):
    clean = [r for r in rows if r.usable]
    across = [0] * 4
    for a, b in pairwise(clean):
        if a.page == b.page and b.index == a.index + 1 and not (a.end or b.start):
            across[cell(a.words[-1], b.words[0])] += 1
    return dict(line_summary([r.words for r in clean]), across=across)


def pair_test(controls):
    """Pair consecutive members of a stratum and exchange all even positions."""
    pending = {}
    wins = losses = pairs = 0

    def hits(a, b):
        return sum(cell(x, y) == 0 for x, y in zip(a[::2], b[1::2]))

    for key, a in controls:
        if key not in pending:
            pending[key] = a
            continue
        b = pending.pop(key)
        pairs += 1
        diff = hits(a, a) + hits(b, b) - hits(a, b) - hits(b, a)
        wins += diff > 0
        losses += diff < 0
    n = wins + losses
    tail = sum(comb(n, k) for k in range(wins, n + 1)) / 2**n
    return {"pairs": pairs, "wins": wins, "losses": losses, "tail": tail}


def order(rows):
    return dict(
        ordering.analyze(r.words for r in rows),
        swaps=pair_test(
            ((r.page, len(r.words), r.start, r.end), r.words) for r in rows
        ),
    )


def alternatives(lines):
    """Count distinct streams under within-line, within-signature permutations."""
    total = 1
    for line in lines:
        groups = defaultdict(Counter)
        for word in line[1:-1]:
            key = (
                word.endswith("y"),
                word.startswith("qo"),
                word.endswith("m"),
                len(tokenize_merged_glyphs(word)),
            )
            groups[key][word] += 1
        for counts in groups.values():
            total *= factorial(counts.total()) // prod(
                factorial(n) for n in counts.values()
            )
    return total


def edition(meta, rows):
    pages = {page: (tags, []) for page, tags in meta.items()}
    for r in rows:
        pages[r.page][1].extend(r.words)
    words = [w for r in rows for w in r.words]
    clean = [r for r in rows if r.usable]
    return {
        "pages": len(meta),
        "records": len(rows),
        "tokens": len(words),
        "types": len(set(words)),
        "dropped": sum(r.dropped for r in rows),
        "interrupted": sum(len(r.parts) > 1 for r in rows),
        "positions": positional(rows),
        "log2_floor": alternatives(r.words for r in clean).bit_length() - 1,
        "primary": order(clean),
        "strict": order([r for r in clean if not r.ambiguous]),
        "sheets": sheets.analyze(pages),
    }


def generated(records, rows, meta):
    """Match generated P records to nonempty ZL P records, then use the ZL mask."""
    prose = [x for x in records if x["line_type"] in ("start", "body", "end")]
    pages = {page: (tags, []) for page, tags in meta.items()}
    keep = []
    for r, x in zip((r for r in rows if r.words), prose, strict=True):
        if r.page != x["folio"]:
            raise ValueError(f"Layout mismatch at {r.page}.{r.locus}")
        pages[r.page][1].extend(x["tokens"])
        if r.usable:
            keep.append(x["tokens"])
    return dict(line_summary(keep), sheet_match=sheets.analyze(pages)["match"])


def compute():
    from model import continuous, replay

    zl, it = [parse(verified(DATA / name)) for name in SOURCES]
    results = {"ZL": edition(*zl), "IT": edition(*it)}
    results["V13"] = generated(replay.generate(), zl[1], zl[0])
    results["V12"] = {
        str(seed): generated(continuous.generate(seed), zl[1], zl[0])
        for seed in range(20261202, 20261207)
    }
    return results


if __name__ == "__main__":
    print(json.dumps(compute(), indent=2, sort_keys=True))
