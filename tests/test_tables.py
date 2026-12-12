import json
import unittest
from pathlib import Path

from paper.tables import render


class TableTest(unittest.TestCase):
    def test_paper_values_use_the_intended_denominators(self):
        results = json.loads((Path(__file__).parents[1] / "results.json").read_text())
        output = render(results)
        for value in [
            "5.20",
            "1.30",
            "1.20",
            "12,753",
            "22,091",
            "0.814",
            "0.775",
            "6,052",
            "6,179",
            "1,968.35",
            "2,061.35",
            "15.40",
            "0.81",
        ]:
            self.assertIn(value, output)
        results["ZL"]["positions"]["within"][0] *= 2
        self.assertIn("10.40", render(results))
