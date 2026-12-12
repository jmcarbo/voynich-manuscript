"""Directed y-final to qo-initial adjacency under two line-wise order nulls."""

from collections.abc import Iterable, Sequence
from fractions import Fraction
from itertools import pairwise
from math import ceil

# exp(x) > sum(x**k / k! for k=0,...,20) > 10 at this rational x.
LN10_UPPER = Fraction(23025851, 10_000_000)


def _line(words: Sequence[str], fixed: bool, observed: int) -> tuple[Fraction, int]:
    """Return exact expected hits and an upper bound on the range width.

    Under uniform permutation of m labelled occurrences each distinct ordered
    pair is adjacent in (m-1)! of m! permutations, by gluing the pair. Among
    a eligible predecessors and b eligible successors, subtract the overlap to
    exclude self-pairs. Each fixed endpoint sees a uniform interior neighbor.
    Every hit uses one distinct predecessor and one distinct successor, so
    the smaller of the two available counts bounds hits above, zero below.
    """
    if len(words) < (4 if fixed else 2):
        return Fraction(observed), 0
    pool = words[1:-1] if fixed else words
    x = int(fixed and words[0].endswith("y"))
    y = int(fixed and words[-1].startswith("qo"))
    a = sum(w.endswith("y") for w in pool)
    b = sum(w.startswith("qo") for w in pool)
    both = sum(w.endswith("y") and w.startswith("qo") for w in pool)
    return Fraction(a * b - both + x * b + y * a, len(pool)), min(a + x, b + y)


def _summary(observed: int, expected: Fraction, denominator: int) -> dict:
    # Hoeffding for independent line totals. Round the log bound toward
    # zero at three decimal places, using an upper bound on ln(10).
    log_upper = 0
    if observed > expected and denominator:
        exponent = -2 * (observed - expected) ** 2 / denominator
        log_upper = ceil(1000 * exponent / LN10_UPPER) / 1000
    return {
        "expected": str(expected),
        "expected_decimal": float(expected),
        "sum_range_squared": denominator,
        "log10_upper": log_upper,
    }


def analyze(lines: Iterable[Sequence[str]]) -> dict:
    """Analyze cleaned uninterrupted lines. Never form pairs across lines."""
    n = observed = 0
    full_mean = fixed_mean = Fraction()
    full_sum = fixed_sum = 0
    for words in lines:
        n += 1
        hits = sum(a.endswith("y") and b.startswith("qo") for a, b in pairwise(words))
        observed += hits
        mean, width = _line(words, False, hits)
        full_mean += mean
        full_sum += width**2
        mean, width = _line(words, True, hits)
        fixed_mean += mean
        fixed_sum += width**2
    return {
        "lines": n,
        "observed": observed,
        "shuffle": _summary(observed, full_mean, full_sum),
        "fixed_endpoints": _summary(observed, fixed_mean, fixed_sum),
    }
