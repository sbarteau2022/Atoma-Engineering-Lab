#!/usr/bin/env python3
# Provenance: written in this repository, 2026-12-25, with gov2_read.py. Tests of the reader at each threshold of
# draft PR-GOV-2, on rows and small session folders made here; none of it is a recorded session.
# Usage: python3 -I -B scripts/verify/test_gov2_read.py
import contextlib
import io
import json
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gov2_read as g  # noqa: E402

RECEIPT = "ab" * 32


def session(**over):
    s = dict(accepted=True, outcome="Finished", replays=True, resets=1, reports=[900], skipped=0, turns=9, trigger=401, new=100, cached=1000,
             unreported=0, models={g.MODEL}, rereads=0, outside=0, leaks=[], first="f", seconds=60)
    s.update(over)
    return s


def write(d, name, body):
    path = os.path.join(d, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(body)


def folder(d, arm="A", outcome="Finished", checks=("PASS",) * 4, usages=((1000, 900), (2000, 1500)),
           extra="", status="status:200", model=g.MODEL, resets=1, sent=2,
           focus="split om-core f crates/om-core/src/log.rs 1 130\n"):
    write(d, "RUN.txt", "session s001\nstart 2026-12-25T10:00:00Z end 2026-12-25T10:02:05Z om-loop exit 0\n")
    loop = f"outcome: {outcome}\nturns: 2\nhttp_exchanges: {sent}\nresets: {resets}\n"
    loop += "".join(f"reset: number={i + 1} turn=2 report_bytes=800 budget_bytes=900 cuts=0\n" for i in range(resets))
    loop += "replay: the same chain\n"
    if arm == "A":
        loop += (f"governor: acted, reset_trigger_permille=401 (the plan's: 800), "
                 f"priced again from past-runs.txt, receipt={RECEIPT}\n")
    write(d, "loop.out", loop)
    write(d, "focus.txt", focus)
    write(d, "verify.txt", "".join(f"{c} cargo x\n" for c in checks))
    call = {"function": {"name": "file_read", "arguments": '{"path": "a"}'}}
    log = "om-relay-v1\tmode=live\n"
    for n, usage in enumerate(usages, start=1):
        log += f"seq={n}\trequest=0\tforwarded=0\toutcome={status}\tcontent_type=x\n"
        write(d, f"record/exchanges/{n:06d}.request.json", f"request {n}{extra if n == 2 else ''}")
        write(d, f"record/exchanges/{n:06d}.forwarded.json", f"forwarded {n}")
        body = {"model": model, "choices": [{"message": {"tool_calls": [call]}}], "usage": {"prompt_tokens": 5}}
        if usage:
            body["usage"] = {"prompt_tokens": usage[0], "prompt_tokens_details": {"cached_tokens": usage[1]}}
        write(d, f"record/exchanges/{n:06d}.response.body", json.dumps(body))
    write(d, "record/relay.log", log)


class Lines(unittest.TestCase):
    def test_p1_needs_the_upper_end_below_one(self):
        self.assertEqual(g.p1(0.8, 0.9999), "holds")
        self.assertEqual(g.p1(0.8, 1.0), "falsified")

    def test_p2_at_its_three_edges(self):
        self.assertEqual(g.p2(0.0, -0.10, 0.1), "holds")
        self.assertEqual(g.p2(0.0, -0.1001, 0.1), "open")
        self.assertEqual(g.p2(-0.0999, -0.2, 0.0), "open")
        self.assertEqual(g.p2(-0.10, -0.2, 0.1), "falsified")
        self.assertEqual(g.p2(-0.02, -0.05, -0.0001), "falsified")
        self.assertEqual(g.p2(184 / 224 - 0.1 - 184 / 224, -0.2, 0.1), "falsified")

    def test_p3_names_each_of_its_faults(self):
        good = {1: {"K": [session(trigger=None)], "A": [session()]}}
        self.assertEqual(g.p3(good), [])
        for bad in (dict(replays=False), dict(trigger=None), dict(first="other"), dict(leaks=["x"])):
            self.assertEqual(len(g.p3({1: {"K": [session()], "A": [session(**bad)]}})), 1, bad)
        two = {1: {"K": [session(), session(first="g")], "A": [session(), session()]}}
        self.assertEqual(len(g.p3(two)), 2, "K's own first requests differ")

    def test_verdict_at_each_threshold(self):
        ok = ["holds"] * 3
        one = {g.MODEL}
        self.assertEqual(g.verdict(6, 6, one, 100, 200, ok), "PASS")
        self.assertIn("7 tasks lost", g.verdict(7, 0, one, 200, 200, ok))
        self.assertIn("no cached count", g.verdict(0, 7, one, 200, 200, ok))
        self.assertIn("99 of A's 200", g.verdict(0, 0, one, 99, 200, ok))
        self.assertIn("named", g.verdict(0, 0, {g.MODEL, "other"}, 200, 200, ok))
        self.assertTrue(g.verdict(7, 0, one, 200, 200, ["falsified"] * 3).startswith("INCONCLUSIVE"))
        self.assertEqual(g.verdict(0, 0, one, 200, 200, ["holds", "open", "falsified"]), "FAIL")
        self.assertEqual(g.verdict(0, 0, one, 200, 200, ["holds", "open", "holds"]), "INCONCLUSIVE: P2 is open")

    def test_ratio_counts_failed_work_and_an_arm_with_none_accepted(self):
        self.assertEqual(g.ratio([(100, 1, 60, 1), (100, 1, 60, 0)]), 1.2)
        self.assertEqual(g.ratio([(100, 1, 60, 0)]), math.inf)
        self.assertEqual(g.ratio([(100, 0, 60, 1)]), 0.0)

    def test_cost_prices_cached_tokens(self):
        s = [session(new=100, cached=1000), session(new=1, cached=0)]
        self.assertEqual((g.cost(s), g.cost(s, 1000), g.cost(s, 250)), (201.0, 1101.0, 351.0))

    def test_ends_are_the_named_draws_and_repeat(self):
        v = list(range(1, 10_001))
        self.assertEqual(g.ends(v, 0.025), (250, 9751))
        self.assertEqual(g.ends(v, 0.05), (500, 9501))
        rows = [(1, 1, 0, 1), (0, 1, 1, 1), (1, 1, 1, 1)]
        d = g.draws(rows, g.difference)
        self.assertEqual(d, g.draws(rows, g.difference))
        self.assertAlmostEqual(sum(d) / len(d), 0.0, delta=0.02)


class Sessions(unittest.TestCase):
    def read(self, **how):
        with tempfile.TemporaryDirectory() as d:
            folder(d, **how)
            return g.read_session(d)

    def test_a_session_is_read_whole(self):
        s = self.read()
        self.assertEqual((s["new"], s["cached"], s["resets"], s["reports"], s["turns"]), (600, 2400, 1, [800], 2))
        self.assertEqual((s["trigger"], s["rereads"], s["seconds"], s["accepted"]), (401, 1, 125, True))
        self.assertEqual((s["leaks"], s["outside"]), ([], 0))
        self.assertEqual(s["first"], g.hashlib.sha256(b"forwarded 1").hexdigest())
        self.assertEqual(self.read(sent=1)["outside"], 1)

    def test_acceptance_needs_the_session_s_end_and_all_four_checks(self):
        self.assertFalse(self.read(outcome="TurnLimit")["accepted"])
        self.assertTrue(self.read(outcome="TurnsDone")["accepted"])
        self.assertFalse(self.read(outcome="TurnsDone", checks=("PASS",) * 3 + ("FAIL",))["accepted"])
        self.assertFalse(self.read(checks=("PASS",) * 3 + ("FAIL",))["accepted"])
        self.assertFalse(self.read(checks=("PASS",) * 3)["accepted"])

    def test_a_long_session_needs_the_four_checks_of_each_crate(self):
        focus = "split om-ir f a 1 130\nsplit om-core g b 1 130\nsplit om-ir h c 1 130\n"
        self.assertTrue(self.read(focus=focus, checks=("PASS",) * 8)["accepted"])
        self.assertFalse(self.read(focus=focus)["accepted"])
        self.assertFalse(self.read(focus=focus, checks=("PASS",) * 7 + ("FAIL",))["accepted"])

    def test_a_session_the_upstream_stopped_is_not_counted(self):
        self.assertIsNone(self.read(outcome="ModelFailed(RateLimited)"))
        self.assertIsNotNone(self.read(outcome="ModelFailed(Malformed)"))
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(g.read_session(d))

    def test_a_reply_without_a_cached_count_is_unreported_and_a_failed_one_is_not(self):
        self.assertEqual(self.read(usages=((1000, 900), None))["unreported"], 1)
        self.assertEqual(self.read(usages=((1000, 1001),))["unreported"], 1)
        self.assertEqual(self.read(usages=(None,), status="status:500")["unreported"], 0)

    def test_a_request_that_names_the_receipt_or_the_record_leaks(self):
        self.assertEqual(len(self.read(extra=RECEIPT)["leaks"]), 1)
        self.assertEqual(len(self.read(extra=" cat /c3s/out/run/past-runs.txt")["leaks"]), 1)
        self.assertEqual(len(self.read(extra=" ls /c3s/out/run")["leaks"]), 1)
        self.assertEqual(len(self.read(extra=" /c3s/out/run/works.txt")["leaks"]), 1)
        self.assertEqual(self.read(extra=" /c3s/scratch /c3s/out/run/work /c3s/out/run/shell-tmp/a")["leaks"], [])

    def test_a_reset_that_came_due_and_was_not_made_is_counted(self):
        with tempfile.TemporaryDirectory() as d:
            folder(d)
            self.assertEqual(g.read_session(d)["skipped"], 0)
            loop = g.text(os.path.join(d, "loop.out"))
            # Turn 2 has its reset, so its fault is the memory port's; turn 7 has none.
            write(d, "loop.out", loop + "faults: 3\n"
                  "fault: turn=2 site=Reset { number: 1 } text=the memory is full\n"
                  "fault: turn=7 site=Reset { number: 2 } text=reset 2: the report cannot be rendered\n"
                  "fault: turn=8 site=ModelCall { attempt: 1 } text=status=502\n")
            s = g.read_session(d)
            self.assertEqual((s["skipped"], s["resets"]), (1, 1))

    def test_missing_reset_lines_or_requests_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            folder(d)
            write(d, "loop.out", g.text(os.path.join(d, "loop.out")).replace("resets: 1", "resets: 2"))
            self.assertRaises(g.Refused, g.read_session, d)
            folder(d)
            os.remove(os.path.join(d, "record/exchanges/000002.request.json"))
            self.assertRaises(g.Refused, g.read_session, d)


class Whole(unittest.TestCase):
    def test_a_block_with_a_cheaper_arm_a_passes_and_a_short_one_is_refused(self):
        tasks = {t: {"K": [session(trigger=None, new=200 + t)] * 4, "A": [session()] * 4} for t in range(1, 57)}
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            g.report("block", tasks)
        self.assertTrue(said.getvalue().endswith("\nPASS\n"), said.getvalue())
        with tempfile.TemporaryDirectory() as d:
            write(d, "plan.txt", "om-gov2-plan 1 block\ns001 task 1 repeat 1 arm K\n")
            self.assertRaises(g.Refused, g.read_run, d)

    def test_the_turn_start_pilot_reads_arm_t_in_a_s_place(self):
        with tempfile.TemporaryDirectory() as d:
            plan = [f"s{2 * i + j:03d} task {i % 5 + 1} repeat {i // 5 + 1} arm {'KT'[j]}\n" for i in range(10) for j in range(2)]
            write(d, "plan.txt", "om-gov2-plan 1 turns\n" + "".join(plan))
            for i in range(20):
                folder(os.path.join(d, f"sessions/s{i:03d}"), arm="K")
            kind, tasks = g.read_run(d)
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                g.report(kind, tasks)
            self.assertIn("arm A: sessions 10 accepted 10 (calling finish 10) ", said.getvalue())
            self.assertIn("arm A above is arm T", said.getvalue())
            write(d, "plan.txt", "om-gov2-plan 1 turns\n" + "".join(plan).replace("arm T", "arm E"))
            self.assertRaises(g.Refused, g.read_run, d)

    def test_a_task_that_lost_a_session_leaves_both_arms(self):
        tasks = {t: {"K": [session(trigger=None, new=200)], "A": [session()]} for t in range(1, 6)}
        tasks[5]["A"] = [None]
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            g.report("pilot", tasks)
        self.assertIn("5 tasks, 1 lost a session", said.getvalue())
        self.assertIn("arm K: sessions 4 ", said.getvalue())


if __name__ == "__main__":
    unittest.main()
