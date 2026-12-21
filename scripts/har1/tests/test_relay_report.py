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
- Report: record files written by this test (inputs of the test, not
  results) give a known table: the floor is read on PILOT records only, the
  pools are not mixed, cost is compared only over tasks both arms ended the
  same way, a missing measure prints "absent".
"""
import contextlib
import http.client
import http.server
import io
import json
import os
import pathlib
import sys
import tempfile
import threading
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
    def __init__(self):
        self.seen = []
        up = self

        class H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                up.seen.append((self.path, self.rfile.read(n), self.headers.get("Authorization")))
                data = json.dumps(ANSWER).encode()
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
