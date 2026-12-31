"""Reset clock boundary tests for the PLE observer. Provenance: written here for om-ple, 2026-12-30."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from observe import timing_matches


class ReadbackTiming(unittest.TestCase):
    def test_untimed_is_only_allowed_for_a_matching_readback_event(self):
        call = dict(tool="restate", turn=7, index=0, disposition="restated", ending="passed",
                    took_ms={"absent": "the loop read its clock on one side of it only"})
        row = ["tool", "run", "7", "0", "0", ""]
        self.assertTrue(timing_matches(row, call))
        self.assertFalse(timing_matches(row, dict(call, turn=6)))
        self.assertFalse(timing_matches(row, dict(call, tool="calc")))
        self.assertFalse(timing_matches(row, dict(call, took_ms={"absent": "lost"})))
        self.assertFalse(timing_matches(row[:4] + ["4", ""], call))
        self.assertFalse(timing_matches(row, dict(call, took_ms=1)))
        refusal = dict(call, disposition="refused", ending="refused_by_rule")
        self.assertTrue(timing_matches(row[:5] + ["readback_wrong"], refusal))
        self.assertTrue(timing_matches(row[:5] + ["readback_due"], dict(refusal, tool="write_file")))
        self.assertFalse(timing_matches(row[:5] + ["readback_wrong"], dict(refusal, tool="calc")))
