"""Regression targets computed from the six archived, unmodified JSONL outputs."""

import unittest

from model import continuous, digest, layout, replay


class ReplayTests(unittest.TestCase):
    def test_layout_exposure(self):
        pages = layout()
        self.assertEqual(len(pages), 227)
        lines = [line for page in pages for line in page["lines"]]
        self.assertEqual(len(lines), 5345)
        self.assertEqual(sum("avail_glyph" in line for line in lines), 3346)
        self.assertEqual(sum("w_glyph" in line for line in lines), 783)
        for line in lines:
            if line["para"] is None:
                self.assertEqual(set(line), {"para", "line_type", "n_words"})
            else:
                width = "w_glyph" if line["para_last_line"] else "avail_glyph"
                self.assertEqual(
                    set(line),
                    {
                        "para",
                        "line_type",
                        "para_last_line",
                        "is_true_para_start",
                        width,
                    },
                )

    def test_integer_replay(self):
        rows, counters = replay.run()
        self.assertEqual(len(rows), 5345)
        self.assertEqual(sum(len(r["tokens"]) for r in rows), 38535)
        self.assertEqual(
            counters,
            {
                "table_lookups": 96198,
                "words_written": 38535,
                "wax_glances": 8968,
                "marker_moves": 111288,
            },
        )
        self.assertEqual(
            digest(rows),
            "4bd196f20c1ee2fb83d90660c249d630efd27fca93788a671d8c32e868b89a5d",
        )

    def test_continuous_replay(self):
        expected = (
            "7ae2318797345f389a97c71ec8e732420298f4e74142be8a68cd69387fff3d05",
            "6e36176552e5775205a4f572c248c9f3dd6b8828485df526158d8994c84a90c7",
            "3b94088f210affb84260cdce23b0634ee93108a5dbfc6c77fdf1f4203442df56",
            "29aaff5cfd771640b4da6111447e6cea766464a0d84d4983277a17d57679bdce",
            "a4741c1451a5c17f7e131752086d1377695c39fba5c754545a6c69a9d5201c3e",
        )
        for seed, target in enumerate(expected, 20261202):
            with self.subTest(seed=seed):
                self.assertEqual(digest(continuous.generate(seed)), target)
