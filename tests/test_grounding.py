"""Small examples plus independent benchmarks from the earlier page experiment."""

import unittest
from collections import Counter

from grounding import LABELS, SHEETS, assignments, contrast, evaluate, train, windows


class GroundingTest(unittest.TestCase):
    def test_blocks_and_missingness(self):
        names = {p for sheet in SHEETS for p in sheet}
        self.assertEqual(len(names), 20)
        self.assertEqual(names, set(LABELS))
        self.assertEqual(Counter(LABELS.values()), {0: 5, 1: 10, None: 5})
        self.assertEqual(len(list(assignments())), 60)
        self.assertEqual(set(SHEETS[2]), {"f77r", "f77v", "f82r", "f82v"})

    def test_no_conjugate_in_training(self):
        labels = train(SHEETS[2], LABELS)
        self.assertTrue(set(labels).isdisjoint(SHEETS[2]))
        self.assertEqual(Counter(labels.values()), {1: 8, 0: 3})

    def test_quarter_order_without_middle(self):
        lines = [[str(i)] for i in range(11)]
        self.assertEqual(windows(lines), (Counter(["0", "1"]), Counter(["9", "10"])))
        with self.assertRaises(ValueError):
            windows([["a"]])

    def test_planted_contrast(self):
        vocab = {p: Counter(["a" if y else "b"] * 8) for p, y in LABELS.items()}
        self.assertEqual(contrast(Counter(["a"]), vocab, train(SHEETS[2], LABELS)), 1.0)
        self.assertEqual(
            contrast(Counter(["b"]), vocab, train(SHEETS[2], LABELS)), -1.0
        )
        texts = {p: [[w] for w in counts.elements()] for p, counts in vocab.items()}
        result = evaluate(texts)
        self.assertEqual(result["vocabulary"], 1.0)
        self.assertEqual(result["length"], 0.5)
        for p in ["f82r", "f82v"]:
            texts[p] = [["b"]] * 4 + [["a"]] * 4
        self.assertEqual(evaluate(texts)["f82r"]["change"], 2.0)

    def test_tied_classes(self):
        result = evaluate({p: [["x"]] * 8 for p in LABELS})
        self.assertEqual(result["vocabulary"], 0.5)
        self.assertEqual(result["tail_count"], 60)
        self.assertEqual(result["f82v"]["change"], 0)


class RingTest(unittest.TestCase):
    def test_ring_is_first_c_record_not_first_line(self):
        from rings import read

        counts, outer = read("""<f71v.1,@Lz> a
<f71v.2,@Cc> b.c,c.d?
<f71v.3,@Cc> d.e
<f1r.1,@P0> a.b
""")
        self.assertEqual(outer, {"f71v": {"b", "c"}})
        self.assertEqual(counts, {"a": 2, "b": 2, "c": 2, "d": 1, "e": 1})

    def test_rank_is_inclusive(self):
        from rings import summarize

        sets = {"p": {"a", "b"}, "q": {"a", "c"}, "r": {"a", "d"}}
        result = summarize(sets, "p", "q")
        self.assertEqual(result["common"], 1)
        self.assertEqual(result["union"], 3)
        self.assertEqual(result["at_least"], 3)
        self.assertEqual(result["adjacent_at_least"], 2)

    def test_all_twelve_panels(self):
        from rings import PANELS, synthetic

        rows = [
            {"folio": p, "line_type": kind, "tokens": [x]}
            for p in PANELS
            for kind, x in [("label", "cap"), ("other", "outer"), ("other", "inner")]
        ]
        self.assertEqual(synthetic(rows), {p: {"outer"} for p in PANELS})

    def test_adjacent_pairs_do_not_share_a_panel(self):
        from rings import split_signs

        sets = {"a": {"x"}, "b": {"x"}, "c": {"y"}, "d": {"y"}, "e": {"z"}}
        pairs = (("a", "b"), ("c", "d"))
        self.assertEqual(split_signs(sets, pairs), {"possible": 3, "at_least": 1})
        self.assertEqual(
            split_signs({key: {"x"} for key in sets}, pairs),
            {"possible": 3, "at_least": 3},
        )


class PlantTest(unittest.TestCase):
    def test_caption_counts_require_whole_words_in_paragraphs(self):
        from grounding import plant_check

        text = """<f102r2>   <! $Q=S $B=1>
<f102r2.21,@Lf>  <!212>abc
<f102r2.22,@Lf>  xyz
<f102r2.23,@Lc>  xyz
<f102r1>   <! $Q=S $B=1>
<f102r1.1,@Lf>  abc
<f18v>   <! $Q=C $B=2>
<f18v.1,@P0>  abc.abc.axyz
<f23r>   <! $Q=C $B=2>
<f23r.1,@P0>  xabc
"""
        self.assertEqual(
            plant_check(text),
            {"sheets": ["S1"], "paragraph_hits": {"abc": 2, "xyz": 0}},
        )
