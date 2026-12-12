"""Small exact oracles for the paired-leaf randomization."""

import json
import unittest

import sheets


def sheet(quire, bifolium, left, right, words, **tags):
    meta = {"Q": quire, "B": str(bifolium), "I": "H", "L": "A", "H": "1"} | tags
    ids = [f"f{leaf}{side}" for leaf in [left, right] for side in "rv"]
    return {
        key: (meta.copy(), line.split()) for key, line in zip(ids, words, strict=True)
    }


class SheetTest(unittest.TestCase):
    def test_pools_both_sides_and_preserves_quire_halves(self):
        # Left distributions (1,0) and (1/2,1/2), right (3/4,1/4) and (0,1).
        pages = sheet("A", 1, 1, 12, ["a", "a", "a a a", "b"])
        pages.update(sheet("A", 2, 2, 11, ["a", "b", "b", "b"]))
        result = sheets.analyze(pages)
        self.assertEqual(result["pairs"], 2)
        self.assertEqual(result["assignments"], 2)
        score = result["match"]
        self.assertAlmostEqual(score["observed"], (0.75 + 0.5) / 2)
        self.assertAlmostEqual(score["expected"], (0.75 + 0.5 + 0.5 + 0) / 4)
        self.assertAlmostEqual(score["excess"], 0.1875)
        self.assertEqual(score["at_least"], 1)
        self.assertEqual(score["p"], 0.5)
        self.assertAlmostEqual(
            result["affinity"]["observed"], (0.75**0.5 + 0.5**0.5) / 2
        )
        self.assertEqual(result, sheets.analyze(dict(reversed(list(pages.items())))))
        json.dumps(result, allow_nan=False)

    def test_joint_tail_includes_ties_and_weights_by_pair(self):
        # A has one perfect assignment out of six; B has two out of two.
        pages = {}
        for i, word in enumerate("abc", 1):
            pages.update(sheet("A", i, i, 7 - i, [word] * 4))
        for i in [1, 2]:
            pages.update(sheet("B", i, 6 + i, 11 - i, ["z", "z", "x", "x"]))
        result = sheets.analyze(pages)
        self.assertEqual(result["assignments"], 12)
        self.assertEqual(len(result["strata"]), 2)
        for key in ["match", "affinity"]:
            self.assertEqual(result[key]["at_least"], 2)
            self.assertAlmostEqual(result[key]["p"], 1 / 6)
            self.assertAlmostEqual(result[key]["observed"], 3 / 5)
            self.assertAlmostEqual(result[key]["expected"], 1 / 5)

    def test_incomplete_or_incomparable_sheets_are_excluded(self):
        pages = {}
        for i in range(1, 7):
            pages.update(sheet("A", i, i, 13 - i, ["a"] * 4))
        del pages["f1r"]
        pages["f2v"][0]["I"] = "S"
        pages["f3r"][1].clear()
        pages["f4r1"] = pages.pop("f4r")
        for meta, _ in pages.values():
            if meta["B"] == "5":
                meta["H"] = "@"
        with self.assertRaisesRegex(ValueError, "strat"):
            sheets.analyze(pages)
        pages.update(sheet("A", 7, 13, 14, ["b"] * 4))
        result = sheets.analyze(pages)
        self.assertEqual(result["pairs"], 2)
        self.assertEqual(len(result["excluded"]), 5)
