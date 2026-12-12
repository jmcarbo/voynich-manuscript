"""Small exact checks for the two within-line randomization models."""

import json
import math
import unittest
from fractions import Fraction
from itertools import permutations, product

import ordering


def count(words):
    return sum(
        words[i][-1:] == "y" and words[i + 1][:2] == "qo" for i in range(len(words) - 1)
    )


class OrderingTest(unittest.TestCase):
    def test_exact_moments_against_labelled_permutations(self):
        # The four token classes include overlapping indicators and duplicates.
        for n in range(6):
            for line in product(("a", "y", "qo", "qoy"), repeat=n):
                result = ordering.analyze([line])
                self.assertEqual(result["observed"], count(line))
                for name in ("shuffle", "fixed_endpoints"):
                    if name == "shuffle":
                        draws = permutations(line)
                    elif n < 4:
                        draws = [line]
                    else:
                        draws = (
                            line[:1] + p + line[-1:] for p in permutations(line[1:-1])
                        )
                    counts = [count(p) for p in draws]
                    model = result[name]
                    mean = Fraction(sum(counts), len(counts))
                    self.assertEqual(Fraction(model["expected"]), mean, (line, name))
                    self.assertEqual(model["expected_decimal"], float(mean))
                    self.assertGreaterEqual(
                        model["sum_range_squared"], (max(counts) - min(counts)) ** 2
                    )
                    tail = sum(x >= count(line) for x in counts) / len(counts)
                    self.assertLessEqual(math.log10(tail), model["log10_upper"])

    def test_independent_lines_and_rounding(self):
        # y qo a a and a y qo a each have E=1/4 under full shuffle.
        lines = [["y", "qo", "a", "a"], ["a", "y", "qo", "a"]]
        result = ordering.analyze(iter(lines))
        self.assertEqual(result["lines"], 2)
        self.assertEqual(result["observed"], 2)
        for key, mean in (("shuffle", "1/2"), ("fixed_endpoints", "1")):
            model = result[key]
            self.assertEqual(model["expected"], mean)
            self.assertEqual(model["sum_range_squared"], 2)
            exact = -((2 - float(Fraction(mean))) ** 2) / math.log(10)
            self.assertTrue(exact <= model["log10_upper"] < exact + 0.001)
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))

    def test_trivial_bounds_and_no_cross_line_hits(self):
        for lines in ([], [["y"], ["qo"]], [["qo", "a", "a", "y"]]):
            result = ordering.analyze(lines)
            self.assertEqual(result["observed"], 0)
            for key in ("shuffle", "fixed_endpoints"):
                self.assertEqual(result[key]["log10_upper"], 0)

    def test_log_upper_bound_certificate(self):
        x = ordering.LN10_UPPER
        # A partial sum of exp(x) already exceeds 10, hence x > ln(10).
        self.assertIsInstance(x, Fraction)
        self.assertGreater(sum(x**k / math.factorial(k) for k in range(21)), 10)
