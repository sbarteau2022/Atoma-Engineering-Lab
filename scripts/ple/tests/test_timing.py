"""Reset clock boundary tests for the PLE observer. Provenance: written here for om-ple, 2026-12-30."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from observe import post_tool_cache, timing_matches


class ReadbackTiming(unittest.TestCase):
    def test_cache_reports_missing_usage_separately_from_zero_and_skips_retries(self):
        tool = dict(turn=1, tool="calc", disposition="ran")
        call = dict(turn=2, input=100, cached={"absent": "unknown"}, attempt=1)
        detail = dict(tool_call_rows=[tool, tool, dict(tool, turn=2), dict(tool, turn=3),
                                     dict(tool, turn=4, disposition="refused")], model_calls=[call])
        self.assertIsNone(post_tool_cache(detail)["hits"])
        detail["model_calls"] += [dict(call, turn=3, cached=0), dict(call, turn=4, cached=80),
                                  dict(call, turn=4, attempt=2, cached=100), dict(call, turn=5, cached=90)]
        self.assertEqual(post_tool_cache(detail), dict(eligible=3, reported=2, absent=1,
                                                      hits=1, cached_tokens=80, input_tokens=200))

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
