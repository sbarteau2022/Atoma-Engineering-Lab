#!/usr/bin/env python3
"""The counting relay (proxy.py) and the report (adapter.py report), with no
suite and no network: loopback only.

Provenance: written in this repository (2026-12-20) for the shared PR-HAR-1
adapter.

Usage: python3 -I -B scripts/har1/tests/test_relay_report.py

- Relay: a loopback endpoint (http.server) answers every request with one
  tool call; the relay forwards body and path unchanged (with the endpoint
  URL's own path in front), logs each exchange with the endpoint's own token
  counts, never writes a header, and refuses the request that comes after
  step_limit + 1 replies with calls in one turn (the suite's force-quit).
- The relay logs the endpoint's finish_reason when it is one of the
  protocol's words ("length" is a reply cut at the output cap), never free
  text.
- An answer that arrives after the client closed its connection is logged
  `delivered` 0, is not a reply of the turn for the step limit, and the
  audit then asks for the request alone; a delivered answer the record does
  not hold is still a miss.
- Run options: --context-window and --max-output-tokens are refused by name
  without --track PR-HAR-1-API, and an --arm-flag that needs om-loop's
  finish tool or shell is refused, each before anything is started.
- Report limits: the limits of each track and arm are printed with the
  count of replies cut at the output cap; records of one track and arm
  under different limits are refused, naming both values.
- Report: record files written by this test (inputs of the test, not
  results) give a known table: the floor is read on PILOT records only, the
  pools are not mixed, cost is compared only over tasks both arms ended the
  same way, a missing measure prints "absent".
"""
import contextlib
import hashlib
import http.client
import http.server
import io
import json
import os
import pathlib
import socket
import sys
import tempfile
import threading
import time
import unittest

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import adapter  # noqa: E402
import adapter_log  # noqa: E402
import proxy  # noqa: E402

ANSWER = {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
    {"id": "c1", "type": "function", "function": {"name": "ls", "arguments": "{\"a\":true}"}}]}}],
    "usage": {"prompt_tokens": 7, "completion_tokens": 3}}
SECRET = "Bearer not-a-key-test-value"


class Upstream:
    def __init__(self, answer=None):
        self.seen = []
        self.answer = ANSWER if answer is None else answer
        self.hold = None  # an Event: the answer waits for it
        self.arrived = threading.Event()
        up = self

        class H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                up.seen.append((self.path, self.rfile.read(n), self.headers.get("Authorization")))
                up.arrived.set()
                if up.hold is not None:
                    up.hold.wait(10)
                data = json.dumps(up.answer).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def url(self):
        return f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


def post(url, body):
    host, port = url.split("//")[1].split(":")
    c = http.client.HTTPConnection(host, int(port), timeout=10)
    c.request("POST", "/chat/completions", body=body,
              headers={"Content-Type": "application/json", "Authorization": SECRET})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


class RelayTest(unittest.TestCase):
    def test_forward_count_and_step_limit(self):
        up = Upstream()
        d = tempfile.mkdtemp(prefix="har1-relay-")
        log = os.path.join(d, "endpoint.log")
        limit = 3
        relay = proxy.Relay(up.url(), log, None, limit).start()
        try:
            statuses = [post(relay.url, b'{"n":%d}' % i)[0] for i in range(limit + 3)]
        finally:
            relay.stop()
            up.stop()
        # limit + 1 replies with calls are forwarded; the next request is refused.
        self.assertEqual(statuses, [200] * (limit + 1) + [503, 503])
        self.assertTrue(relay.step_limit_hit)
        self.assertEqual([p for p, _, _ in up.seen], ["/v1/chat/completions"] * (limit + 1))
        self.assertEqual([b for _, b, _ in up.seen], [b'{"n":%d}' % i for i in range(limit + 1)])
        self.assertEqual({a for _, _, a in up.seen}, {SECRET})  # passed through
        ev = adapter_log.read(log)
        self.assertEqual([e["forwarded"] for e in ev], ["1"] * (limit + 1) + ["0", "0"])
        self.assertEqual([e.get("prompt_tokens") for e in ev[: limit + 1]], ["7"] * (limit + 1))
        self.assertEqual(json.loads(ev[0]["calls"]), [["ls", "{\"a\":true}"]])
        with open(log, "rb") as f:
            self.assertNotIn(b"not-a-key-test-value", f.read())


    def test_an_answer_the_client_did_not_wait_for_is_logged_as_not_delivered(self):
        up = Upstream()
        up.hold = threading.Event()
        d = tempfile.mkdtemp(prefix="har1-relay-")
        log = os.path.join(d, "endpoint.log")
        limit = 0  # one reply with calls is allowed in the turn, the next request is refused
        relay = proxy.Relay(up.url(), log, None, limit).start()
        try:
            host, port = relay.url.split("//")[1].split(":")
            body = b'{"n":0}'
            s = socket.create_connection((host, int(port)), timeout=10)
            s.sendall(b"POST /chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                      b"Content-Length: %d\r\n\r\n" % len(body) + body)
            self.assertTrue(up.arrived.wait(10))
            s.close()  # the client stops waiting while the endpoint is still answering
            up.hold.set()
            up.hold = None
            for _ in range(1000):  # until the relay has logged that exchange
                if relay.exchanges:
                    break
                time.sleep(0.01)
            self.assertEqual(relay.exchanges, 1)
            # The answer nobody received is no reply of the turn: this one is still forwarded.
            first = post(relay.url, b'{"n":1}')[0]
            second = post(relay.url, b'{"n":2}')[0]
        finally:
            relay.stop()
            up.stop()
        self.assertEqual((first, second), (200, 503))
        ev = adapter_log.read(log)
        self.assertEqual([(e["forwarded"], e.get("delivered")) for e in ev],
                         [("1", "0"), ("1", "1"), ("0", None)])
        self.assertEqual(ev[0]["prompt_tokens"], "7")  # the endpoint's spend is still logged

    def exchange_of(self, answer):
        up = Upstream(answer)
        d = tempfile.mkdtemp(prefix="har1-relay-")
        log = os.path.join(d, "endpoint.log")
        relay = proxy.Relay(up.url(), log, None, 3).start()
        try:
            self.assertEqual(post(relay.url, b"{}")[0], 200)
        finally:
            relay.stop()
            up.stop()
        (ev,) = adapter_log.read(log)
        return ev

    def test_the_finish_reason_is_logged_when_it_is_a_protocol_word(self):
        cut = {"choices": [{"message": {"role": "assistant", "content": "half a"}, "finish_reason": "length"}],
               "usage": {"prompt_tokens": 7, "completion_tokens": 512}}
        self.assertEqual(self.exchange_of(cut)["finish_reason"], "length")
        called = dict(ANSWER, choices=[dict(ANSWER["choices"][0], finish_reason="tool_calls")])
        self.assertEqual(self.exchange_of(called)["finish_reason"], "tool_calls")
        # No word, a word outside the protocol's, and a non-string are not logged.
        self.assertNotIn("finish_reason", self.exchange_of(ANSWER))
        for odd in ("anything else\nkind: forged", 7, None):
            answer = {"choices": [{"message": {"role": "assistant", "content": "x"}, "finish_reason": odd}]}
            self.assertNotIn("finish_reason", self.exchange_of(answer), odd)
        self.assertIsNone(proxy._finish_reason(b'{"choices":[{"finish_reason":"length"}]}', "text/plain"))
        self.assertIsNone(proxy._finish_reason(b"not json", "application/json"))
        self.assertIsNone(proxy._finish_reason(b'{"choices":[]}', "application/json"))
        self.assertEqual(proxy._finish_reason(b'{"choices":[{"finish_reason":"length"}]}', "application/json"),
                         "length")


class AuditOfModelCalls(unittest.TestCase):
    """audit() on a record written by this test: which model calls count as
    held when an answer was, or was not, handed to the arm."""

    def audit_of(self, exchanges, held):
        d = tempfile.mkdtemp(prefix="har1-audit-")
        arm = os.path.join(d, "arm")
        os.makedirs(os.path.join(arm, "store"))
        with open(os.path.join(arm, "loop.log"), "wb") as f:
            f.write(b"chain")
        with open(os.path.join(arm, "transcript.sha256"), "w") as f:
            for body in held:
                f.write(f"{hashlib.sha256(body).hexdigest()}  x\n")
        w = adapter_log.Writer(os.path.join(d, "endpoint.log"))
        for request, response, fields in exchanges:
            w.event("exchange", [("turn", 1), ("status", 200), ("forwarded", 1)] + fields,
                    [("request", request), ("response", response)])
        adapter_log.Writer(os.path.join(d, "server.log"))
        return adapter.audit(d, arm, os.path.join(d, "server.log"), os.path.join(d, "endpoint.log"))

    def test_an_answer_not_delivered_asks_for_the_request_alone(self):
        got = self.audit_of([
            (b"q1", b"a1", [("delivered", 1)]),   # held
            (b"q2", b"a2", [("delivered", 0)]),   # the arm left: the request is enough
            (b"q3", b"a3", [("delivered", 1)]),   # delivered and not held: a miss
            (b"q4", b"a4", [("delivered", 0)]),   # not even the request: a miss
            (b"q5", b"a5", []),                   # a log from before the field: read as delivered
        ], held=[b"q1", b"a1", b"q2", b"q3", b"q5"])
        self.assertEqual(got, (2, 5, ["model_call_3", "model_call_4", "model_call_5"]))


def write_record(root, **kv):
    base = {"record": "har1-result v1", "track": "PR-HAR-1-API", "arm": "OM-A", "set": "M",
            "pool": "PILOT", "read_pool_flag": "none", "pass": "0", "ended_by_arm_and_checker_fails": "0",
            "replay": "pass", "audit": "4/4", "tokens_endpoint": "10", "wall_seconds": "1.0", "tool_calls": "1"}
    base.update({k: str(v) for k, v in kv.items()})
    d = os.path.join(root, base["track"], base["arm"], base["entry"])
    os.makedirs(d)
    with open(os.path.join(d, "record.txt"), "w") as f:
        for k, v in base.items():
            f.write(f"{k}: {v}\n")


def report(root):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        adapter.main(["report", "--results", root])
    return buf.getvalue().splitlines()


class ReportTest(unittest.TestCase):
    def test_floor_on_pilot_and_same_way_cost(self):
        root = tempfile.mkdtemp(prefix="har1-report-")
        # PILOT: OM-A 0/40, OM-B 0/40 -> CP upper 95% of 0/40 is 0.0881: not floored
        # at 40 tasks; a DEV pass must not move the PILOT reading.
        for i in range(40):
            write_record(root, entry=f"e{i}", arm="OM-A")
            write_record(root, entry=f"e{i}", arm="OM-B", tokens_endpoint=20)
        write_record(root, entry="d0", arm="OM-A", pool="DEV", read_pool_flag="DEV", **{"pass": 1})
        out = report(root)
        self.assertIn("READ OUTSIDE PILOT: d0 (DEV), asked with --read-pool", out)
        self.assertTrue(any(x.startswith("PR-HAR-1-API | M | PILOT | OM-A | 40 | 0 | 0.0881") for x in out), out)
        self.assertTrue(any(x.startswith("PR-HAR-1-API | M | DEV | OM-A | 1 | 1 | 1.0000") for x in out), out)
        self.assertIn("FLOORED PR-HAR-1-API set M: no (best arm's CP upper 95% 0.0881; floor 5%; "
                      "read on PILOT tasks)", out)
        self.assertIn("cost PR-HAR-1-API M PILOT tokens_endpoint over 40 tasks ended the same way: "
                      "OM-A 400.000 OM-B 800.000", out)

    def test_floored_and_absent(self):
        root = tempfile.mkdtemp(prefix="har1-report-")
        for i in range(80):
            write_record(root, entry=f"e{i}", tokens_endpoint="absent", replay="absent", audit="absent")
        out = report(root)
        # 0/80: upper bound 1 - 0.025^(1/80) = 0.04506 < 5%.
        self.assertIn("FLOORED PR-HAR-1-API set M: yes (best arm's CP upper 95% 0.0451; floor 5%; "
                      "read on PILOT tasks)", out)
        self.assertTrue(any(x.endswith("| absent | absent") for x in out), out)
        self.assertIn("cost per passed task PR-HAR-1-API M PILOT OM-A: not printed (0 passed; needs 10)", out)

    def test_cost_only_over_tasks_ended_the_same_way(self):
        root = tempfile.mkdtemp(prefix="har1-report-")
        # e0..e4: both pass; e5..e9: OM-A passes, OM-B fails; e10..e14: both fail.
        for i in range(15):
            a_pass = 1 if i < 10 else 0
            b_pass = 1 if i < 5 else 0
            write_record(root, entry=f"e{i}", arm="OM-A", tokens_endpoint=10, **{"pass": a_pass})
            write_record(root, entry=f"e{i}", arm="OM-B", tokens_endpoint=1000, **{"pass": b_pass})
        out = report(root)
        self.assertIn("cost PR-HAR-1-API M PILOT tokens_endpoint over 10 tasks ended the same way: "
                      "OM-A 100.000 OM-B 10000.000", out)
        # 10 passes print a cost per passed task (150 tokens / 10); 5 do not.
        self.assertIn("cost per passed task PR-HAR-1-API M PILOT OM-A: 15.0 tokens (10 passed)", out)
        self.assertIn("cost per passed task PR-HAR-1-API M PILOT OM-B: not printed (5 passed; needs 10)", out)

    def test_no_pilot_means_no_floor_reading(self):
        root = tempfile.mkdtemp(prefix="har1-report-")
        write_record(root, entry="d1", pool="DEV", read_pool_flag="DEV")
        out = report(root)
        self.assertIn("FLOORED PR-HAR-1-API set M: absent (no PILOT task recorded)", out)


class ReportLimits(unittest.TestCase):
    """The limits a track's runs were given, the replies cut at the output
    cap, and the refusal to pool records made under different limits."""

    NEW = {"context_window": 262144, "max_output_tokens": 8192, "replies_over_512_tokens": 2}

    def refused(self, root):
        import argparse

        with self.assertRaises(adapter.AdapterError) as e:
            adapter.cmd_report(argparse.Namespace(results=root))
        return str(e.exception)

    def test_the_limits_and_the_cut_replies_are_printed_per_arm(self):
        root = tempfile.mkdtemp(prefix="har1-limits-")
        for i, cut in enumerate((0, 3, 1)):
            write_record(root, entry=f"e{i}", arm="OM-A", replies_cut_at_output_cap=cut, **self.NEW)
        # Another arm of the same track may have other limits: it is another population.
        write_record(root, entry="e0", arm="OM-B", replies_cut_at_output_cap=5, replies_over_512_tokens=0,
                     context_window=16384, max_output_tokens=512)
        out = report(root)
        self.assertIn("limits PR-HAR-1-API OM-A: context window 262144, output cap 8192", out)
        self.assertIn("replies cut at the output cap (finish_reason length) PR-HAR-1-API OM-A: 4 over 3 records", out)
        self.assertIn("replies over 512 tokens PR-HAR-1-API OM-A: 6 over 3 records", out)
        self.assertIn("limits PR-HAR-1-API OM-B: context window 16384, output cap 512", out)
        self.assertIn("replies cut at the output cap (finish_reason length) PR-HAR-1-API OM-B: 5 over 1 records", out)

    def test_a_record_from_before_the_options_has_the_fixed_limits_and_no_cut_count(self):
        root = tempfile.mkdtemp(prefix="har1-limits-")
        write_record(root, entry="e0", replies_over_512_tokens=1)
        write_record(root, entry="e2", replies_over_512_tokens=0)
        write_record(root, entry="e1", replies_over_512_tokens=1, replies_cut_at_output_cap=2,
                     context_window=adapter.CONTEXT_CAP, max_output_tokens=adapter.MAX_NEW_TOKENS)
        out = report(root)
        self.assertIn("limits PR-HAR-1-API OM-A: context window 16384, output cap 512", out)
        self.assertIn("replies cut at the output cap (finish_reason length) PR-HAR-1-API OM-A: "
                      "absent for 2 of 3 records", out)
        self.assertIn("replies over 512 tokens PR-HAR-1-API OM-A: 2 over 3 records", out)

    def test_records_of_one_track_and_arm_under_different_limits_are_not_pooled(self):
        root = tempfile.mkdtemp(prefix="har1-limits-")
        write_record(root, entry="e0", replies_cut_at_output_cap=0, **self.NEW)
        write_record(root, entry="e1", replies_cut_at_output_cap=0, **dict(self.NEW, context_window=131072))
        why = self.refused(root)
        self.assertIn("track PR-HAR-1-API arm OM-A", why)
        self.assertIn("different context window values", why)
        self.assertIn("262144 (e0) and 131072 (e1)", why)
        root = tempfile.mkdtemp(prefix="har1-limits-")
        write_record(root, entry="e0", replies_cut_at_output_cap=0, **self.NEW)
        write_record(root, entry="e1", set="S", replies_cut_at_output_cap=0,
                     **dict(self.NEW, max_output_tokens=4096))
        why = self.refused(root)
        self.assertIn("different output cap values", why)
        self.assertIn("8192 (e0) and 4096 (e1)", why)
        # A record from before the options beside one under new limits: the fixed 16384 is named.
        root = tempfile.mkdtemp(prefix="har1-limits-")
        write_record(root, entry="e0")
        write_record(root, entry="e1", replies_cut_at_output_cap=0, **self.NEW)
        self.assertIn("16384 (e0) and 262144 (e1)", self.refused(root))
        # The command exits 1 with the words on stderr.
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(adapter.main(["report", "--results", root]), 1)
        self.assertIn("are not pooled", err.getvalue())


class RunOptions(unittest.TestCase):
    """`run` refuses, before it starts anything, a track option outside the
    track, limits that cannot hold, and an arm flag that needs a tool no
    run offers."""

    def gate(self, **kv):
        import argparse

        root = tempfile.mkdtemp(prefix="har1-options-")
        path = os.path.join(root, "MANIFEST")
        with open(path, "w", encoding="utf-8") as f:
            f.write("p5 step_limit 20\ntask multi_turn_base_0 set M bucket 0 pool PILOT\n")
        ns = dict(manifest=path, entry="multi_turn_base_0", track=None, read_pool=None, context_window=None,
                  max_output_tokens=None, arm="no-such-arm", arm_flag=[])
        ns.update(kv)
        with self.assertRaises(adapter.AdapterError) as e:
            adapter.cmd_run(argparse.Namespace(**ns))
        self.assertEqual(os.listdir(root), ["MANIFEST"])
        return str(e.exception)

    def test_the_two_options_belong_to_the_track_alone(self):
        why = self.gate(context_window=262144)
        self.assertIn("--context-window is an option of --track PR-HAR-1-API alone", why)
        self.assertIn("16384", why)
        why = self.gate(max_output_tokens=8192)
        self.assertIn("--max-output-tokens is an option of --track PR-HAR-1-API alone", why)
        self.assertIn("512", why)
        # With the track both are taken: the next check (the arm) is what refuses.
        for kv in ({}, {"context_window": 262144}, {"max_output_tokens": 8192},
                   {"context_window": 262144, "max_output_tokens": 8192}):
            self.assertIn("arm 'no-such-arm'", self.gate(track="PR-HAR-1-API", **kv), kv)
        self.assertIn("arm 'no-such-arm'", self.gate())

    def test_the_replies_cut_at_the_output_cap_are_the_forwarded_length_answers(self):
        up = Upstream({"choices": [{"message": {"role": "assistant", "content": "half a"},
                                    "finish_reason": "length"}]})
        d = tempfile.mkdtemp(prefix="har1-cut-")
        log = os.path.join(d, "endpoint.log")
        relay = proxy.Relay(up.url(), log, None, 3).start()
        try:
            for _ in range(2):
                post(relay.url, b"{}")
            up.answer = dict(ANSWER, choices=[dict(ANSWER["choices"][0], finish_reason="tool_calls")])
            post(relay.url, b"{}")
            up.answer = ANSWER  # no finish_reason at all
            post(relay.url, b"{}")
        finally:
            relay.stop()
            up.stop()
        ex = adapter_log.read(log)
        self.assertEqual(len(ex), 4)
        self.assertEqual(adapter.cut_replies(ex), 2)
        # An exchange the relay answered itself (not forwarded) is no reply of the endpoint.
        self.assertEqual(adapter.cut_replies([dict(ex[0], forwarded="0")] + ex[1:]), 1)
        self.assertEqual(adapter.cut_replies([]), 0)

    def test_the_values_a_run_gets(self):
        import argparse

        def limits(track, window, cap):
            return adapter.run_limits(argparse.Namespace(track=track, context_window=window, max_output_tokens=cap))

        self.assertEqual(limits(None, None, None), (16384, 512))
        self.assertEqual(limits("PR-HAR-1-API", None, None), (16384, 512))
        self.assertEqual(limits("PR-HAR-1-API", 262144, None), (262144, 512))
        self.assertEqual(limits("PR-HAR-1-API", None, 8192), (16384, 8192))
        self.assertEqual(limits("PR-HAR-1-API", 262144, 8192), (262144, 8192))

    def test_limits_that_cannot_hold_are_refused(self):
        self.assertIn("--context-window 0: a positive", self.gate(track="PR-HAR-1-API", context_window=0))
        self.assertIn("--max-output-tokens -1: a positive", self.gate(track="PR-HAR-1-API", max_output_tokens=-1))
        why = self.gate(track="PR-HAR-1-API", max_output_tokens=16384)
        self.assertIn("the output cap 16384 (--max-output-tokens) does not fit in the context window 16384", why)
        why = self.gate(track="PR-HAR-1-API", context_window=512)
        self.assertIn("the output cap 512 (--max-output-tokens) does not fit in the context window 512", why)
        self.assertIn("arm 'no-such-arm'", self.gate(track="PR-HAR-1-API", context_window=513))

    def test_an_arm_flag_that_needs_finish_or_the_shell_is_refused(self):
        for flags, named in ((["--stall-limit", "3"], "--stall-limit"),
                             (["--hooks", "--verifier", "engineering_verify"], "--verifier"),
                             (["--executor-label=slice-a"], "--executor-label"),
                             (["--legacy-history"], "--legacy-history"),
                             (["--pre-live-plan"], "--pre-live-plan"),
                             (["--build-tool", "echo", "--build-tool", "shell"], "--build-tool shell")):
            why = self.gate(arm="OM-B", arm_flag=flags)
            self.assertIn(f"--arm-flag {named}: it needs om-loop's finish tool or its shell", why, flags)
            self.assertIn("--no-builtin-tools", why)
        # Flags that need neither pass the check.
        self.assertIsNone(adapter.arm_flags_offer_only_task_tools(
            ["--hooks", "--build-tool", "echo", "--reset-trigger-permille", "700", "shell"]))
        self.assertIsNone(adapter.arm_flags_offer_only_task_tools([]))


class RunGate(unittest.TestCase):
    """`run` refuses, before it starts anything, an entry the manifest does
    not list, one it removes (the category kept out of set M included) and one
    whose documents cannot be offered."""

    def refusal(self, lines, entry):
        import argparse

        root = tempfile.mkdtemp(prefix="har1-gate-")
        path = os.path.join(root, "MANIFEST")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(["p5 step_limit 20"] + lines) + "\n")
        with self.assertRaises(adapter.AdapterError) as e:
            adapter.cmd_run(argparse.Namespace(manifest=path, entry=entry))
        return str(e.exception)

    def test_a_removed_an_unlisted_and_an_unofferable_entry_are_refused(self):
        task = "task multi_turn_miss_func_1 set {} bucket 0 pool PILOT"
        removed = "removed multi_turn_miss_func_1 rule miss_func_out_of_set_M (note)"
        why = self.refusal([task.format("M"), removed], "multi_turn_miss_func_1")
        self.assertIn("is removed by the manifest", why)
        self.assertIn("miss_func_out_of_set_M", why)
        why = self.refusal([task.format("excluded")], "multi_turn_miss_func_1")
        self.assertIn("is removed by the manifest", why)
        why = self.refusal([task.format("M")], "multi_turn_base_0")
        self.assertIn("is not in the manifest", why)
        why = self.refusal(["task simple_python_109 set S bucket 0 pool PILOT",
                            "conversion simple_python_109 refused 1 first any"], "simple_python_109")
        self.assertIn("cannot be offered", why)


if __name__ == "__main__":
    unittest.main()
