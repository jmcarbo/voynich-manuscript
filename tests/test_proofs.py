"""Finite examples for Propositions 5 and 6. The general proofs are in the paper."""

import unittest
from collections import Counter
from itertools import permutations

from analysis import alternatives, line_summary
from model import tokenize_merged_glyphs


class ProofExamples(unittest.TestCase):
    def test_equal_width_figure_and_invariance(self):
        first = ["sor", "chor", "cthoiin", "cthy", "qokaiin"]
        other = ["sor", "cthoiin", "chor", "cthy", "qokaiin"]
        self.assertEqual(alternatives([first]), 2)
        self.assertEqual(line_summary([first]), line_summary([other]))
        self.assertEqual(
            [len(tokenize_merged_glyphs(w)) for w in first],
            [len(tokenize_merged_glyphs(w)) for w in other],
        )

    def test_count_counts_distinct_strings_not_labelled_permutations(self):
        interiors = ("ab", "ab", "ad", "am", "qy", "ar")
        line = ["start", *interiors, "end"]
        arrangements = {
            p for p in permutations(interiors) if p[3] == "am" and p[4] == "qy"
        }
        self.assertEqual(len(arrangements), 12)
        self.assertEqual(alternatives([line]), len(arrangements))

    def test_same_visible_distribution_for_each_message_and_no_message(self):
        for size in range(2, 33):
            no_message = Counter(range(size))
            for message in range(size):
                emitted = [(message + key) % size for key in range(size)]
                self.assertEqual(Counter(emitted), no_message)
                for key, index in enumerate(emitted):
                    self.assertEqual((index - key) % size, message)
