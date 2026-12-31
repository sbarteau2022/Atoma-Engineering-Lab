"""Offline regressions for independent engineering review.
Provenance: written here for PLE, 2026-12-31.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class PreSubmit(unittest.TestCase):
    def check_case(self, value, status, code):
        with tempfile.TemporaryDirectory() as tmp:
            case, out = Path(tmp) / "case.json", Path(tmp) / "audit"
            case.write_text(json.dumps(value))
            ran = subprocess.run([sys.executable, "-IB", str(ROOT / "pre_submit.py"),
                                  "--case", str(case), "--out", str(out)], capture_output=True)
            self.assertEqual(ran.returncode, code, ran.stderr)
            self.assertEqual(json.loads((out / "result.json").read_bytes())["status"], status)

    def test_units_and_limits(self):
        case = json.loads((ROOT / "scenarios/example.json").read_bytes())
        self.check_case(case, "pass", 0)
        case["limits"][0]["estimate"]["within"] = "L/30"
        self.check_case(case, "review", 3)
        case["limits"][0]["estimate"]["within"] = "near"
        case["givens"]["fy"]["value"] = 1
        self.check_case(case, "fail", 1)

    def test_axis_claims_must_match_geometry_convention(self):
        sys.path.insert(0, str(ROOT / "cad_audit"))
        try:
            import drawing
        finally:
            sys.path.pop(0)
        data = json.loads((ROOT / "cad_audit/plate.json").read_bytes())
        drawing.parse(json.dumps(data))
        data["axes"].update(x="width", y="length")
        with self.assertRaises(drawing.Unsupported):
            drawing.parse(json.dumps(data))
