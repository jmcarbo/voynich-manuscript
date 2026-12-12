"""Finite counterexamples and small acceptance cases for the visual study."""

import unittest
from itertools import permutations, product

from retrieval import compare, index, matrix, profile


class RetrievalTest(unittest.TestCase):
    def setUp(self):
        self.text = """<f1r> <! $Q=A $B=1 $I=H>
<f1r.1,@P0> aaa.bbb.ccc
<f1r.2,@Lz> ddd
<f1v> <! $Q=A $B=1 $I=H>
<f1v.1,@P0> aaa.eee
<f2r> <! $Q=A $B=2 $I=P>
<f2r.1,@Lf> aaa
<f2r.2,+Lf> <!1>bbb.ddd
<f2r.3,@Lf> ddd
<f2r.4,!Lf> ???
<f2r.5,@P0> ddd
"""

    def test_exact_or_rule_on_paragraphs_and_exclusions(self):
        data = index(self.text)
        self.assertEqual(data["raw"], 4)
        self.assertEqual(data["herbal_pages"], 2)
        self.assertEqual(
            data["hits"], {"f2r.1": ["f1r", "f1v"], "f2r.2": ["f1r"], "f2r.3": []}
        )
        self.assertEqual(profile(data["hits"]), [3, 1, 1, 1])

    def test_distinguish_separate_uniqueness_from_intersection(self):
        a = index(self.text)
        b = index(self.text.replace("aaa.eee", "eee"))
        common = compare(a, b)
        self.assertEqual(common["counts"], [3, 1, 2, 0])
        self.assertEqual(common["singletons"], {"f2r.2": "f1r"})

    def test_crossed_matrices_and_missing_targets(self):
        data = index(self.text)
        pairs = {"f2r.2": "f1v", "f2r.3": "f1r"}
        self.assertEqual(matrix(data, pairs), [[0, 1], [0, 0]])
        with self.assertRaises(ValueError):
            matrix(data, {"f2r.2": "f2r"})


class BoundsTest(unittest.TestCase):
    def test_separation_radius(self):
        def distance(u, v):
            return sum(a != b for a, b in zip(u, v, strict=True))

        space = list(product((0, 1), repeat=5))
        x = space[0]
        for y in space:
            radius = min(max(distance(z, x), distance(z, y)) for z in space)
            self.assertEqual(radius, (distance(x, y) + 1) // 2)

    def test_three_sheet_constructions(self):
        all_four = range(4)
        independent = list(product(all_four, repeat=3))
        pairwise = [(u, v, (u + v) % 4) for u, v in product(all_four, repeat=2)]
        dependent = [(u, u, u) for u in all_four]
        for sample, size in [(independent, 64), (pairwise, 16), (dependent, 4)]:
            self.assertEqual(len(sample), size)
            self.assertEqual(sample.count((0, 0, 0)), 1)
            for margin in zip(*sample, strict=True):
                for v in all_four:
                    self.assertEqual(margin.count(v), size // 4)
        for i, j in permutations(range(3), 2):
            self.assertEqual(len({(r[i], r[j]) for r in pairwise}), 16)

    def test_permutation_invariance_iff_additive(self):
        for entries in product((0, 1), repeat=9):

            def s(i, j, entries=entries):
                return entries[3 * i + j]

            totals = {
                sum(s(i, j) for i, j in enumerate(p)) for p in permutations(range(3))
            }
            additive = all(
                s(i, j) + s(0, 0) == s(i, 0) + s(0, j)
                for i, j in product(range(3), repeat=2)
            )
            self.assertEqual(len(totals) == 1, additive)


class ArticleBuildTest(unittest.TestCase):
    def test_table_output_uses_inputs(self):
        from visual.tables import profile_row

        self.assertIn("9 & 5 & 1 & 3", profile_row("test", [9, 5, 1, 3]))
        with self.assertRaises(ValueError):
            profile_row("test", [10, 5, 1, 3])

    def test_refuse_changed_scan(self):
        from visual.plates import check

        with self.assertRaises(ValueError):
            check(b"wrong file", "0" * 64)


class TranscriptionTest(unittest.TestCase):
    def test_published_counts_on_pinned_editions(self):
        from corpus import DATA, SOURCES
        from retrieval import study

        if not all((DATA / name).exists() for name in SOURCES):
            self.skipTest("make verify-visual fetches both editions for this check")
        report = study()
        z, i = report["editions"].values()
        self.assertEqual((z["raw"], i["raw"]), (194, 195))
        self.assertEqual(z["counts"], [189, 112, 13, 64])
        self.assertEqual(i["counts"], [190, 110, 12, 68])
        self.assertEqual(report["joint"]["counts"], [187, 117, 15, 55])
        self.assertEqual(report["joint"]["same_words"], [146, 84, 14, 48])
        self.assertEqual(len(report["joint"]["singletons"]), 8)
        self.assertEqual(
            (len(z["hits"]["f89v2.5"]), len(i["hits"]["f89v2.5"])), (16, 14)
        )
        for d in (z, i):
            self.assertEqual(d["herbal_pages"], 128)
            self.assertEqual(d["matrix"], [[0] * 8 for _ in range(8)])
            self.assertEqual(d["alt_matrix"], d["matrix"])
            self.assertEqual(
                {d["sheets"][k] for k in report["anchors"]}, set(d["sheets"].values())
            )
