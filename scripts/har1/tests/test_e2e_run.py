#!/usr/bin/env python3
"""End to end: `adapter.py run` drives om-loop against a scripted
OpenAI-compatible endpoint on loopback, through the relay and the tool
server, and the suite's checker scores what was logged.

Provenance: written in this repository (2026-12-20) for the shared PR-HAR-1
adapter. Needs the pinned suite (tests/suite_paths.py) and an om-loop
binary built with --mcp-arg, --turns-tool and --text-yields; no network.

Usage: HAR1_SUITE=... HAR1_SUITE_PYTHON=... HAR1_SUITE_PYTHON_S=... \\
       HAR1_OM_LOOP=PATH/om-loop python3 -I -B scripts/har1/tests/test_e2e_run.py

The scripted endpoint is a fixture, not a model: for each user turn it
answers with one reply holding every ground-truth call of that turn, then
with a plain text reply (which ends the turn under --text-yields). Its
`usage` reports the request's and the reply's byte lengths divided by 4
(rounded up) as its token counts, which the record carries as the
endpoint's own numbers and om-loop holds against --context-window; they are
a property of the fixture, not a measurement of any tokenizer (whole bytes
would put every multi-turn prompt over the 16384 cap on the first call).

Entries: every bucket-0 entry of sets M and S that the manifest keeps (not
removed, no conversion refusal: the function documents convert and om-loop's
offer takes them). HAR1_E2E_ONLY (comma-separated entry ids) narrows the
list; HAR1_E2E_JOBS sets the parallel runs (default 4).

- RIGHT: each run passes the checker, ends by the turn source's end
  (TurnsDone) or, where the fixture's counts pass om-loop's stop at 900/1000
  of --context-window, ends at the context cap and fails (shown by the
  relay's counts and printed), om-loop's replay reproduces the chain, and audit completeness
  is 100% (every model call, tool call and tool result the relay and the tool
  server counted is held by om-loop's record with the same bytes).
- WRONG: the same entries with one argument of the first call changed fail
  the checker, with replay and audit still complete. The set-M changes the
  checker cannot see (test_suite_oracle.EXPECTED_SILENT, each with its reason
  from the suite's backends) are run and must pass instead.
"""
import concurrent.futures
import http.server
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import suite_paths  # noqa: E402

SUITE = suite_paths.get()
OM_LOOP = os.environ.get("HAR1_OM_LOOP")
if not OM_LOOP or not os.path.isfile(OM_LOOP):
    raise SystemExit("set HAR1_OM_LOOP to the om-loop binary (README.md); this test needs it")

import adapter  # noqa: E402
import adapter_log  # noqa: E402
import split  # noqa: E402
from test_suite_oracle import EXPECTED_SILENT  # noqa: E402

ADAPTER = str(pathlib.Path(adapter.__file__).resolve())
JOBS = int(os.environ.get("HAR1_E2E_JOBS") or 4)
ONLY = [x for x in (os.environ.get("HAR1_E2E_ONLY") or "").split(",") if x]


class Scripted:
    """A loopback endpoint answering /v1/chat/completions from a fixed list
    of replies, one per request, in order."""

    def __init__(self, turns):
        self.replies = []
        for t, calls in enumerate(turns, start=1):
            if calls:
                self.replies.append({"tool_calls": [
                    {"id": f"call_{t}_{i}", "type": "function", "function": {"name": n, "arguments": a}}
                    for i, (n, a) in enumerate(calls)]})
            self.replies.append({"content": f"turn {t} answered"})
        self.served = 0
        self.extra = 0
        me = self

        class H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(n)
                if self.path != "/v1/chat/completions":
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if me.served < len(me.replies):
                    r = me.replies[me.served]
                else:
                    me.extra += 1
                    r = {"content": "no more script"}
                me.served += 1
                msg = {"role": "assistant", "content": r.get("content")}
                if "tool_calls" in r:
                    msg["tool_calls"] = r["tool_calls"]
                doc = {"id": f"x{me.served}", "object": "chat.completion", "choices": [
                    {"index": 0, "message": msg, "finish_reason": "tool_calls" if "tool_calls" in r else "stop"}]}
                prompt = -(-len(body) // 4)
                reply = -(-len(json.dumps(msg)) // 4)
                doc["usage"] = {"prompt_tokens": prompt, "completion_tokens": reply, "total_tokens": prompt + reply}
                data = json.dumps(doc).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def base(self):
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


def suite_argv():
    return ["--suite", SUITE.dir, "--suite-python", SUITE.python, "--suite-python-s", SUITE.python_s]


def read_record(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            k, _, v = line.rstrip("\n").partition(": ")
            out[k] = v
    return out


def run_one(manifest, results, eid, turns, arm_label):
    ep = Scripted(turns)
    try:
        p = subprocess.run([sys.executable, "-I", "-B", ADAPTER, "run", *suite_argv(), "--manifest", manifest,
                            "--entry", eid, "--arm", "OM-A", "--om-loop", OM_LOOP, "--endpoint", ep.base(),
                            "--model", "scripted", "--no-lane", "--results", os.path.join(results, arm_label)],
                           capture_output=True)
    finally:
        ep.stop()
    if p.returncode != 0:
        raise AssertionError(f"{eid} ({arm_label}): adapter run exited {p.returncode}: "
                             f"{p.stderr.decode(errors='replace')[-1500:]}")
    run_dir = os.path.join(results, arm_label, "PR-HAR-1", "OM-A", eid)
    rec = read_record(os.path.join(run_dir, "record.txt"))
    return rec, run_dir, ep.served, ep.extra


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp(prefix="har1-e2e-")
        cls.manifest = os.path.join(cls.root, "MANIFEST")
        p = subprocess.run([sys.executable, "-I", "-B", ADAPTER, "pin", *suite_argv(), "--out", cls.manifest],
                           capture_output=True)
        if p.returncode != 0:
            raise AssertionError(f"pin failed: {p.stderr.decode(errors='replace')[-1500:]}")
        man = adapter.read_manifest(cls.manifest)
        cls.ids = [eid for eid, t in man["task"].items()
                   if t["bucket"] == 0 and t["set"] in ("M", "S") and eid not in man["removed"]
                   and eid not in man["conversion"] and (not ONLY or eid in ONLY)]
        cls.ids.sort(key=lambda e: (adapter.category_of(e), int(e.rsplit("_", 1)[1])))
        cls.right, cls.wrong = {}, {}

        def one(eid):
            gt = SUITE.bridge("gt-calls", eid)["turns"]
            right = run_one(cls.manifest, cls.root, eid, gt, "right")
            changed, what = adapter.change_one_argument(gt)
            wrong = run_one(cls.manifest, cls.root, eid, changed, "wrong") if changed is not None else None
            return eid, gt, right, wrong, what

        with concurrent.futures.ThreadPoolExecutor(max_workers=JOBS) as ex:
            for eid, gt, right, wrong, what in ex.map(one, cls.ids):
                cls.right[eid] = (gt, right)
                cls.wrong[eid] = (what, wrong)
        counts = {}
        for eid in cls.ids:
            c = counts.setdefault(adapter.category_of(eid), [0, 0, 0])
            c[0] += 1
            c[1] += cls.right[eid][1][0]["pass"] == "1"
            if cls.right[eid][1][0]["end"] == "context_cap":
                print(f"e2e {eid}: the ground-truth script ended at the context cap (fixture counts)",
                      file=sys.stderr)
            w = cls.wrong[eid][1]
            c[2] += w is not None and w[0]["pass"] == "0"
        for cat in adapter.MULTI + adapter.SINGLE:
            c = counts.get(cat, [0, 0, 0])
            print(f"e2e {cat}: bucket-0 entries kept by the manifest {c[0]}, ground-truth script passes {c[1]}, "
                  f"changed-argument script fails {c[2]} (silent by the suite's backends: "
                  f"{sum(1 for e in cls.ids if adapter.category_of(e) == cat and (e, 'change') in EXPECTED_SILENT)})",
                  file=sys.stderr)

    @classmethod
    def later_manifest(cls, ids):
        """A copy of the pinned manifest in which the given
        multi_turn_miss_func entries are set M and not removed: a fixture of
        this test only. The pinned manifest keeps the category out of set M
        (note of 2026-12-20); this copy lets the test drive the held-out
        functions through om-loop's --mcp-tool-from-turn."""
        out = os.path.join(cls.root, "MANIFEST.later-fixture")
        with open(cls.manifest, encoding="utf-8") as f:
            lines = f.read().splitlines()
        keep = []
        for x in lines:
            p = x.split()
            if p[:1] == ["removed"] and p[1] in ids:
                continue
            if p[:1] == ["task"] and p[1] in ids:
                p[3] = "M"
                x = " ".join(p)
            keep.append(x)
        with open(out, "w", encoding="utf-8") as f:
            f.write("\n".join(keep) + "\n")
        return out

    def test_held_out_functions_are_offered_from_their_turn(self):
        man = adapter.read_manifest(self.manifest)
        ids = [e for e, t in man["task"].items() if adapter.category_of(e) == "multi_turn_miss_func"
               and t["bucket"] == 0 and (not ONLY or e in ONLY)]
        self.assertTrue(all("miss_func_out_of_set_M" in man["removed"].get(e, []) for e in ids))
        if not ids:
            return
        fixture = self.later_manifest(set(ids))
        results = os.path.join(self.root, "later")

        def one(eid):
            gt = SUITE.bridge("gt-calls", eid)["turns"]
            held = SUITE.bridge("tool-names", eid)["held_out"]
            right = run_one(fixture, results, eid, gt, "right")
            changed, what = adapter.change_one_argument(gt)
            wrong = run_one(fixture, results, eid, changed, "wrong")
            return eid, gt, held, right, wrong, what

        with concurrent.futures.ThreadPoolExecutor(max_workers=JOBS) as ex:
            done = list(ex.map(one, ids))
        passed = failed = capped = silent = 0
        for eid, gt, held, (rec, run_dir, served, extra), wrong, what in done:
            self.check_record(eid, rec, run_dir, served, extra)
            lines = rec["later_tools"].split("; ")
            want = sorted(f"{n} from_user_turn={t}" for t, ns in held.items() for n in ns)
            self.assertEqual(sorted(x.split(" tool_list_changed_at_model_turn=")[0].split(" never_offered")[0]
                                    for x in lines), want, (eid, rec["later_tools"]))
            # No request before the reveal offers a held-out function; the last one does.
            reqs = sorted(f for f in os.listdir(os.path.join(run_dir, "arm", "transcript")) if f.endswith("-request.json"))
            names = []
            for f in reqs:
                with open(os.path.join(run_dir, "arm", "transcript", f), encoding="utf-8") as fh:
                    body = json.load(fh)
                names.append({t["function"]["name"] for t in body.get("tools", [])})
            for ns in held.values():
                for n in ns:
                    self.assertNotIn(n, names[0], eid)
                    if rec["end"] != "context_cap":
                        self.assertIn(n, names[-1], eid)
            if rec["end"] == "context_cap":
                capped += 1
                continue
            self.assertEqual(rec["pass"], "1", (eid, rec["checker"]))
            self.assertTrue(all("tool_list_changed_at_model_turn=" in x for x in lines), (eid, lines))
            passed += 1
            wrec, wdir, wserved, wextra = wrong
            self.check_record(eid, wrec, wdir, wserved, wextra)
            if (eid, "change") in EXPECTED_SILENT:
                self.assertEqual(wrec["pass"], "1", (eid, what, wrec["checker"]))
                silent += 1
                continue
            self.assertEqual(wrec["pass"], "0", (eid, what, wrec["checker"]))
            failed += 1
        print(f"e2e multi_turn_miss_func (fixture manifest, held-out functions by --mcp-tool-from-turn): "
              f"bucket-0 entries {len(ids)}, ground-truth script passes {passed}, ended at the context cap "
              f"{capped}, changed-argument script fails {failed} (silent by the suite's backends: {silent})",
              file=sys.stderr)

    def test_some_entries_ran(self):
        self.assertTrue(self.ids)
        if not ONLY:
            cats = {adapter.category_of(e) for e in self.ids}
            self.assertEqual(cats, set(adapter.MULTI + adapter.SINGLE), cats)

    def check_record(self, eid, rec, run_dir, served, extra):
        self.assertIn(rec["end"], ("arm_stop_turns_done", "context_cap"), (eid, rec))
        if rec["end"] == "context_cap":
            # om-loop stops when the last reported context plus the next
            # reply's output limit passes 900/1000 of --context-window
            # (om-harness-model main.rs window_stop_permille: 900); the
            # fixture's counts must show that.
            last = [e for e in adapter_log.read(os.path.join(run_dir, "endpoint.log"))
                    if e["kind"] == "exchange" and e["forwarded"] == "1"][-1]
            used = int(last["prompt_tokens"]) + int(last["completion_tokens"]) + adapter.MAX_NEW_TOKENS
            self.assertGreater(used * 1000, adapter.CONTEXT_CAP * 900, (eid, used))
            self.assertEqual(rec["pass"], "0", eid)
        self.assertEqual(rec["replay"], "pass", (eid, rec))
        k, _, n = rec["audit"].partition("/")
        self.assertEqual(k, n, (eid, rec["audit"], rec["audit_misses"]))
        self.assertGreater(int(n), 0, eid)
        self.assertEqual(rec["audit_misses"], "none", eid)
        self.assertEqual(int(rec["model_calls"]), served, eid)
        # What the relay counted equals what the endpoint served.
        ex = [e for e in adapter_log.read(os.path.join(run_dir, "endpoint.log")) if e["kind"] == "exchange"]
        self.assertEqual(len(ex), served, eid)

    def test_right_script_passes_with_replay_and_audit(self):
        for eid, (gt, (rec, run_dir, served, extra)) in self.right.items():
            self.check_record(eid, rec, run_dir, served, extra)
            if rec["end"] == "context_cap":
                continue  # the cap, not the calls, ended it (checked above; printed in setUpClass)
            self.assertEqual(rec["pass"], "1", (eid, rec["checker"]))
            self.assertEqual(extra, 0, f"{eid}: om-loop asked for more replies than the script holds")
            self.assertEqual(served, len(self.replies_of(gt)), eid)
            # The tool server executed exactly the scripted calls, in order.
            calls = [(e["tool"], e["args"].decode()) for e in adapter_log.read(os.path.join(run_dir, "adapter.log"))
                     if e["kind"] == "call"]
            self.assertEqual(calls, [(n, a) for t in gt for n, a in t], eid)

    @staticmethod
    def replies_of(gt):
        return [None for t in gt for _ in ((0, 1) if t else (1,))]

    def test_audit_sees_a_missing_record_piece(self):
        # A copy of one run's directory with one response line taken out of
        # transcript.sha256 and the tool result's blob taken out of the store:
        # the audit must name both as misses.
        import shutil
        eid = next(iter(self.right))
        _, (rec, run_dir, _, _) = self.right[eid]
        d = tempfile.mkdtemp(prefix="har1-audit-")
        shutil.copytree(run_dir, os.path.join(d, "r"))
        r = os.path.join(d, "r")
        sums = os.path.join(r, "arm", "transcript.sha256")
        with open(sums) as f:
            lines = f.read().splitlines(keepends=True)
        cut = next(i for i, x in enumerate(lines) if x.rstrip().endswith("001-response.body"))
        with open(sums, "w") as f:
            f.writelines(lines[:cut] + lines[cut + 1:])
        results = [e for e in adapter_log.read(os.path.join(r, "adapter.log")) if e["kind"] == "result"]
        gone = results[0]["result_sha256"]
        os.remove(os.path.join(r, "arm", "store", gone))
        found, total, misses = adapter.audit(r, os.path.join(r, "arm"), os.path.join(r, "adapter.log"),
                                             os.path.join(r, "endpoint.log"))
        # Every tool result with those bytes loses its blob, and one model call its line.
        self.assertEqual(total - found, 1 + sum(1 for e in results if e["result_sha256"] == gone), misses)
        self.assertTrue(any(m.startswith("model_call_") for m in misses), misses)
        self.assertTrue(any(m.startswith("tool_result_") for m in misses), misses)

    def test_wrong_script_fails(self):
        for eid, (what, w) in self.wrong.items():
            self.assertIsNotNone(w, f"{eid}: no argument to change ({what})")
            rec, run_dir, served, extra = w
            self.check_record(eid, rec, run_dir, served, extra)
            want = "1" if (eid, "change") in EXPECTED_SILENT and rec["end"] != "context_cap" else "0"
            self.assertEqual(rec["pass"], want, (eid, what, rec["checker"]))
            if rec["end"] != "context_cap":
                self.assertEqual(extra, 0, eid)


if __name__ == "__main__":
    unittest.main()
