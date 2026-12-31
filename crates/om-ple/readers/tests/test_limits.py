"""Adversarial cases for the PLE survey's unverified limit suggestions.

Provenance: written in this repository (PLE readers, 2026-12-30).
"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from om_read.claims import survey
from om_read.limits import MAX_DOCUMENT, MAX_TOTAL


class Limits(unittest.TestCase):
    def scan(self, text, copies=0):
        with tempfile.TemporaryDirectory() as folder:
            brief = Path(folder) / "brief.md"
            brief.write_text(text, encoding="utf8")
            limits = []
            survey(brief, [brief] * copies, limits)
            return limits

    def test_operators_and_units(self):
        for text, rule in [
            ("Height must not exceed 5 mm", "<= 5 mm"),
            ("Flow may not exceed 16.0 cfs", "<= 16.0 cfs"),
            ("Duct at most 24 in deep", "<= 24 in"),
            ("The lower limit is 2 mm", ">= 2 mm"),
            ("Stress limited to 60 MPa", "<= 60 MPa"),
            ("Gap is not to be less than 3 mm", ">= 3 mm"),
            ("Load no greater than 5 kN", "<= 5 kN"),
            ("Stress < 250 MPa", "< 250 MPa"),
            ("Height ≥ 0.5mm", ">= 0.5 mm"),
            ("Rate greater than 2 m/s", "> 2 m/s"),
            ("Length 7.50 ± 0.01 mm", "== 7.50 +/- 0.01 mm"),
            ("Temperature between −5 and 10 °C", "between -5 10 °C"),
        ]:
            with self.subTest(text=text):
                hit, = self.scan(text)
                self.assertEqual(hit["rule"], rule)
                self.assertEqual(hit["text"], text)
                self.assertIn(hit["quote"], text)
                self.assertEqual(hit["place"]["line"], 1)

    def test_unsafe_or_ambiguous_phrases(self):
        for text in ("Draft gap ≥ 3 mm", "If cold, gap ≥ 3 mm", "Gap is never less than 3 mm",
                     "Bore 30 ± 2%", "Pressure < 5 mmHg", "Rate ≥ 2 mm per second",
                     "Offset >= 0.3 ± 0.1 mm", "at least 7 in length", "1/2 ± 1 mm",
                     "Opening > 2 mm or 6 mm", "3 >= 2 mm", "Length at least 5 widgets"):
            self.assertFalse(self.scan(text), text)

    def test_bounded(self):
        text = "Gap ≥ 3 mm.\n" * 20
        self.assertEqual(len(self.scan(text)), MAX_DOCUMENT)
        self.assertEqual(len(self.scan(text, 8)), MAX_TOTAL)


if __name__ == "__main__":
    unittest.main()
