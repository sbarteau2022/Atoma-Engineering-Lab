#!/usr/bin/env python3
"""ORACLE, NEGATIVE and LOG proofs of the adapter, with no model.

Provenance: written in this repository (2026-12-20) for the shared PR-HAR-1
adapter. Needs the pinned suite (tests/suite_paths.py); no network. It runs
about 200 short processes (four in parallel) and takes a few minutes.

Usage: HAR1_SUITE=... HAR1_SUITE_PYTHON=... [HAR1_SUITE_PYTHON_S=...] \\
       python3 -I -B scripts/har1/tests/test_suite_oracle.py

- ORACLE: the scripted client (mcp_client.py, the subset of the Rust client)
  replays the ground-truth calls of every bucket-0 entry of
  multi_turn_base, multi_turn_miss_param and multi_turn_long_context turn by
  turn through tool_server.py, ending each turn with the turns tool; the
  suite's multi_turn_checker, run on the adapter's log, must pass each one.
  The context-cap removal is not applied here (it needs the model's token
  count; README.md).
- NEGATIVE: the same entries with one call dropped, and with one argument
  changed, must each fail the checker; an entry where a change cannot fail
  is listed in EXPECTED_SILENT with the reason read from the suite.
- LOG: the log's events, in order, hold exactly the argument and result
  bytes the client sent and received (counts, lengths, SHA-256).
"""
import concurrent.futures
import hashlib
import json
import os
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import suite_paths  # noqa: E402

SUITE = suite_paths.get()

import adapter  # noqa: E402
import adapter_log  # noqa: E402
import split  # noqa: E402

CATS = ("multi_turn_base", "multi_turn_miss_param", "multi_turn_long_context")
# Negative cases the suite's checker cannot fail, with the reason read from
# the suite's backends (func_source_code/, pinned wheel). Found by this test's
# run of 2026-12-20; each changed call leaves the state and the results the
# checker compares as they were.
EXPECTED_SILENT = {
    ("multi_turn_base_17", "change"):
        "ls a True -> False: no entry of the directory starts with '.', so ls answers the same "
        "(gorilla_file_system.py GorillaFileSystem.ls)",
    ("multi_turn_long_context_49", "change"):
        "ls a True -> False: as above, no hidden entry in the directory listed",
    ("multi_turn_miss_param_66", "change"):
        "estimate_drive_feasibility_by_mileage distance 450.0 -> 451.5: the answer is only canDrive, "
        "false for both (vehicle_control.py), and the call changes no state",
    ("multi_turn_miss_param_135", "change"):
        "add_to_watchlist stock 'ZETA' -> 'ZETA_changed': ZETA is already on the watchlist and an "
        "unknown symbol is not added (trading_bot.py), so state and answer are the same",
    ("multi_turn_miss_param_139", "change"):
        "add_to_watchlist stock 'ZETA' -> 'ZETA_changed': as above",
    ("multi_turn_miss_param_172", "change"):
        "authenticate_travel client_id: the backend never reads client_id (travel_booking.py "
        "TravelAPI.authenticate_travel), so the token and state are the same",
    # multi_turn_miss_func, driven only by test_e2e_run.py's fixture manifest
    # (the category is out of set M); found by that test's run of 2026-12-21.
    ("multi_turn_miss_func_1", "change"):
        "ls a True -> False: as for multi_turn_base_17, no hidden entry in the directory listed",
    ("multi_turn_miss_func_43", "change"):
        "ls a True -> False: as for multi_turn_base_17, no hidden entry in the directory listed",
    ("multi_turn_miss_func_66", "change"):
        "estimate_drive_feasibility_by_mileage distance 450.0 -> 451.5: as for multi_turn_miss_param_66",
    ("multi_turn_miss_func_161", "change"):
        "authenticate_travel client_id: as for multi_turn_miss_param_172, never read by the backend",
}
JOBS = 4


def pilot_ids(inv):
    return [r["id"] for c in CATS for r in inv["categories"][c] if split.bucket(r["id"]) == 0]


class Oracle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inv = SUITE.bridge("inventory")
        cls.ids = pilot_ids(cls.inv)
        cls.root = tempfile.mkdtemp(prefix="har1-oracle-")
        cls.gt = {}
        cls.results = {}

        def one(eid):
            gt = SUITE.bridge("gt-calls", eid)["turns"]
            pos = adapter.gate_once(SUITE, eid, gt, os.path.join(cls.root, eid, "oracle"))
            neg = {}
            for label, fn in (("drop", adapter.drop_one_call), ("change", adapter.change_one_argument)):
                turns, what = fn(gt)
                if turns is None:
                    neg[label] = (None, what)
                    continue
                r = adapter.gate_once(SUITE, eid, turns, os.path.join(cls.root, eid, label))
                neg[label] = (r, what)
            return eid, gt, pos, neg

        with concurrent.futures.ThreadPoolExecutor(max_workers=JOBS) as ex:
            for eid, gt, pos, neg in ex.map(one, cls.ids):
                cls.gt[eid] = gt
                cls.results[eid] = (pos, neg)
        counts = {}
        for eid, (pos, neg) in cls.results.items():
            c = counts.setdefault(eid.rpartition("_")[0], [0, 0, 0, 0, 0])
            c[0] += 1
            c[1] += pos["valid"]
            c[2] += neg["drop"][0] is not None and not neg["drop"][0]["valid"]
            c[3] += neg["change"][0] is not None and not neg["change"][0]["valid"]
            c[4] += sum(1 for _ in gt)
        for cat, c in sorted(counts.items()):
            print(f"oracle {cat}: bucket-0 entries {c[0]}, ground truth passes {c[1]}, "
                  f"drop-one-call fails {c[2]}, change-one-argument fails {c[3]}", file=sys.stderr)

    def test_bucket0_is_not_empty(self):
        for c in CATS:
            self.assertTrue(any(e.startswith(c + "_") for e in self.ids), c)

    def test_oracle_passes(self):
        bad = {e: p["error_type"] for e, (p, _) in self.results.items() if not p["valid"]}
        self.assertEqual(bad, {})

    def test_negative_fails(self):
        silent = {}
        for e, (_, neg) in self.results.items():
            for label, (r, what) in neg.items():
                if r is None:
                    silent[(e, label)] = what
                elif r["valid"]:
                    silent[(e, label)] = what
        unexpected = {k: v for k, v in silent.items() if k not in EXPECTED_SILENT}
        self.assertEqual(unexpected, {})

    def test_server_results_equal_a_fresh_execution(self):
        # check-m executes the logged calls again in a fresh process; every
        # result text the server sent must be what the suite returns.
        bad = {}
        for e, (pos, neg) in self.results.items():
            for label, r in [("oracle", pos)] + [(k, v[0]) for k, v in neg.items() if v[0] is not None]:
                v = json.loads(r["verdict"])
                if not v["results_reexecuted_equal"]:
                    bad[(e, label)] = v["results_mismatched_at"]
        self.assertEqual(bad, {})

    def test_p7_on_an_entry_whose_backend_reads_the_clock(self):
        # multi_turn_base_15 creates a file: GorillaFileSystem's File keeps the
        # wall clock in _last_modified, which the suite's equality never reads.
        r = adapter.p7_one(SUITE, "multi_turn_base_15", tempfile.mkdtemp(prefix="har1-p7-"))
        self.assertTrue(r["equal"], (r["a"]["states_sha256"], r["b"]["states_sha256"]))
        self.assertTrue(r["a"]["valid"])

    def test_turns_tool_hands_over_the_suite_turns(self):
        # The text after the header of each turns-tool answer is the entry's
        # next user turn as the suite's data file holds it (read here with
        # plain json, not through the adapter), and the last answer ends.
        data = {}
        for cat in CATS:
            with open(os.path.join(SUITE.dir, "bfcl_eval", "data", f"BFCL_v4_{cat}.json"), encoding="utf-8") as f:
                for line in f:
                    d = json.loads(line)
                    data[d["id"]] = [m[0]["content"] for m in d["question"]]
        for e, (pos, _) in self.results.items():
            texts = [json.loads(r)["content"][0]["text"] for kind, _, r in pos["record"]["got"] if kind == "turn"]
            want = ["om-loop turn v1\n" + q for q in data[e][1:]] + ["om-loop turns end v1\n"]
            self.assertEqual(texts, want, e)

    def test_a_session_that_stops_early_fails(self):
        # Only the first turn's calls, then the client stops after one turn
        # hand-over: the suite's runner would hold fewer turns (force-terminated).
        e = next(x for x in self.ids if len(self.gt[x]) >= 2)
        log, _ = adapter.drive(SUITE, e, self.gt[e][:1], tempfile.mkdtemp(prefix="har1-early-"))
        v = SUITE.check(e, log=log)
        self.assertFalse(v["valid"], (e, v))
        self.assertFalse(v["turns_closed"], (e, v))
        # The suite's runner holds fewer turns than the ground truth: the
        # verdict is the force-terminated one, not a state mismatch.
        self.assertEqual(v["error_type"], "multi_turn:force_terminated", (e, v))

    def test_log_holds_what_the_client_sent_and_received(self):
        for e, (pos, _) in self.results.items():
            events = [ev for ev in adapter_log.read(pos["log"])
                      if ev["kind"] in ("call", "result", "turn_end")]
            rec = pos["record"]
            sent = [x for x in rec["sent"]]
            got = [x for x in rec["got"]]
            calls = [ev for ev in events if ev["kind"] in ("call", "turn_end")]
            results = [ev for ev in events if ev["kind"] in ("result", "turn_end")]
            self.assertEqual(len(calls), len(sent), e)
            self.assertEqual(len(results), len(got), e)
            for ev, (_, name, a) in zip(calls, sent):
                self.assertEqual(ev["args"], a, e)
                self.assertEqual(ev["args_sha256"], hashlib.sha256(a).hexdigest(), e)
                self.assertEqual(int(ev["args_len"]), len(a), e)
                if ev["kind"] == "call":
                    self.assertEqual(ev["tool"], name, e)
            for ev, (_, name, r) in zip(results, got):
                self.assertEqual(ev["result"], r, e)
                self.assertEqual(ev["result_sha256"], hashlib.sha256(r).hexdigest(), e)
            n_turns = len(self.gt[e])
            self.assertEqual(sum(1 for ev in events if ev["kind"] == "turn_end"), n_turns, e)


if __name__ == "__main__":
    unittest.main()
