import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from analysis import line_summary, pair_test, positional
from corpus import parse, segments, verified


class CorpusTests(unittest.TestCase):
    def test_interruption_and_uncertainty(self):
        parts, dropped = segments("<%>ol<->ot[a:b]r,ckh<~>qo?.{ch}y<!note><$>")
        self.assertEqual(parts, [["ol"], ["otar", "ckh"], ["chy"]])
        self.assertEqual(dropped, 1)

    def test_page_and_opener(self):
        meta, rows = parse("""<f1r> <! $Q=A $B=1 $H=1>
<f1r.1,@P0> a.b
<f1r.2,+L0> y
<f1r.3,+P0> <%>y.qo
<f1r.4,+P0> a.m<$>
<f1r.5,+P0> ay.qo?.x
<f1r.6,+P0> a<->b
""")
        self.assertEqual(meta["f1r"]["Q"], "A")
        self.assertEqual(len(rows), 5)
        self.assertTrue(rows[1].start)
        self.assertTrue(rows[2].end)
        self.assertEqual([r.usable for r in rows], [True, True, True, False, False])
        self.assertEqual(positional(rows)["across"], [0, 0, 0, 1])

    def test_hash_rejected(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "ZL3b-n.txt"
            path.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                verified(path)


class MeasurementTests(unittest.TestCase):
    def test_counts(self):
        stats = line_summary([["am", "y", "qo", "g"], ["m"]])
        self.assertEqual(stats["final_m"], 1)
        self.assertEqual(stats["other_m"], 1)
        self.assertEqual(stats["within"], [1, 0, 0, 2])

    def test_swaps_keep_positions(self):
        controls = [
            ("a", ["y", "qo"]),
            ("a", ["x", "a"]),
            ("b", ["x", "qo"]),
            ("c", ["y", "a"]),
        ]
        r = pair_test(controls)
        self.assertEqual((r["wins"], r["losses"], r["pairs"]), (1, 0, 1))
        self.assertEqual(r["tail"], 0.5)

    def test_swap_whole_vector(self):
        r = pair_test([(0, ["y", "a", "y", "a"]), (0, ["x", "qo", "x", "qo"])])
        self.assertEqual(r["losses"], 1)
        self.assertEqual(r["tail"], 1.0)


class ReplayComparisonTests(unittest.TestCase):
    def test_mask_is_only_for_lines_and_not_sheet_vocabularies(self):
        from analysis import generated

        rows, meta, records = [], {}, []
        for i in range(1, 5):
            for side in "rv":
                fid = f"f{i}{side}"
                tags, entries = (
                    parse(f"""<{fid}> <! $Q=A $B={min(i, 5 - i)} $H=1 $I=H $L=A>
<{fid}.1,@P0> a<->b
<{fid}.2,+P0> c.d
""")
                )
                meta.update(tags)
                rows.extend(entries)
                records.extend(
                    [
                        {"folio": fid, "line_type": "body", "tokens": [w]}
                        for w in ["y", fid]
                    ]
                )
        result = generated(records, rows, meta)
        self.assertEqual(result["tokens"], 8)
        self.assertEqual(result["sheet_match"]["observed"], 0.25)
        with self.assertRaises(ValueError):
            generated(records[:-1], rows, meta)


class NonidentificationTests(unittest.TestCase):
    def test_duplicates_and_width(self):
        from analysis import alternatives

        # Fixed endpoints, three interchangeable interiors with one duplicate.
        line = ["a", "a", "a", "b", "ab", "y", "m", "qo", "b"]
        self.assertEqual(alternatives([line]), 3)
        self.assertEqual(alternatives([line, line]), 9)
        self.assertEqual(alternatives([["a", "ch", "b", "x"]]), 2)
        self.assertEqual(alternatives([["a", "b", "c"]]), 1)
