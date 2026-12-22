#!/usr/bin/env python3
"""The shared PR-HAR-1 adapter: pins the suite, gates it, runs one entry
through one arm, and reports.

Provenance: written in this repository (2026-12-20) for PR-HAR-1 Amendment 1
(revision 2) and the note of 2026-12-20 after it (ONE_MIND.md). No code of
the suite is carried. README.md in this directory says how to set up the
suite's interpreter and gives every command.

    python3 -I -B scripts/har1/adapter.py pin    --suite DIR --suite-python PY --out MANIFEST [--wheel WHL] [--p7 P7]
    python3 -I -B scripts/har1/adapter.py p7     --suite DIR --suite-python PY --out P7 [--pool PILOT|all] [--jobs N]
    python3 -I -B scripts/har1/adapter.py run    --suite DIR --suite-python PY --manifest MANIFEST --entry ID
                                                 --arm OM-A|OM-B --om-loop PATH --endpoint URL --model NAME
                                                 --results DIR [--read-pool DEV|HELD-OUT] ...
                                                 [--track PR-HAR-1-API [--context-window N] [--max-output-tokens N]]
    python3 -I -B scripts/har1/adapter.py report --results DIR

The driver itself is standard library only and runs under any Python 3.10+;
everything that needs the suite runs as a child under --suite-python
(suite_bridge.py, tool_server.py). JSON passes between the driver and those
children and over the MCP transport; none of it is what the arm's model is
given: the arm reads the MCP tool listing at its own edge
(om-harness-mcp::tool_offer) and gives the model typed declarations.
"""
import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import adapter_log  # noqa: E402
import mcp_client  # noqa: E402
import mcp_json  # noqa: E402
import split  # noqa: E402

MULTI = ("multi_turn_base", "multi_turn_miss_param", "multi_turn_long_context")
EXCLUDED = ("multi_turn_miss_func",)
SINGLE = ("simple_python", "multiple", "parallel", "parallel_multiple")
M_CLASSES = ("GorillaFileSystem", "MathAPI", "MessageAPI", "TwitterAPI", "TicketAPI",
             "TradingBot", "TravelAPI", "VehicleControlAPI")
TRACK_API = "PR-HAR-1-API"
TURNS_TOOL = "adapter_next_turn"
CONTEXT_CAP = 16384
MAX_NEW_TOKENS = 512
WALL_PER_TURN = 60
# om-loop flags that need its `finish` tool or its shell, which no run of
# this adapter offers (--no-builtin-tools); om-loop refuses each beside it.
NEEDS_BUILTIN = ("--stall-limit", "--verifier", "--executor-label", "--legacy-history", "--pre-live-plan")
ADAPTER_FILES = ("adapter.py", "adapter_log.py", "convert.py", "mcp_client.py", "mcp_json.py",
                 "offer_table.py", "proxy.py", "split.py", "suite_bridge.py", "suite_env.py", "tool_server.py")


class AdapterError(Exception):
    pass


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def category_of(eid):
    cat, _, n = eid.rpartition("_")
    if not n.isdigit() or cat not in MULTI + EXCLUDED + SINGLE:
        raise AdapterError(f"entry id {eid!r} names no category of set M or S")
    return cat


def set_of(eid):
    c = category_of(eid)
    return "M" if c in MULTI else "S" if c in SINGLE else "excluded"


# -- the suite's children ---------------------------------------------------

class Suite:
    def __init__(self, suite_dir, python, python_s=None, scratch=None):
        self.dir = os.path.abspath(suite_dir)
        self.python = os.path.abspath(python)
        self.python_s = os.path.abspath(python_s or python)
        self.scratch = scratch or tempfile.mkdtemp(prefix="har1-suite-")
        if not os.path.isfile(self.python) or os.path.islink(self.python):
            raise AdapterError(f"the suite interpreter {self.python!r} is not a regular file: om-loop pins the "
                               "tool server's program by its bytes and refuses a symlink (make the venv with --copies)")
        if not os.path.isfile(self.python_s):
            raise AdapterError(f"the set S interpreter {self.python_s!r} does not exist")
        if not os.path.isfile(os.path.join(self.dir, "bfcl_eval", "__init__.py")):
            raise AdapterError(f"{self.dir!r} holds no unpacked bfcl_eval package")

    def bridge(self, *args, python=None):
        scratch = tempfile.mkdtemp(prefix="bridge-", dir=self.scratch)
        cmd = [python or self.python, "-I", "-B", os.path.join(HERE, "suite_bridge.py"),
               "--suite", self.dir, "--scratch", scratch, *args]
        p = subprocess.run(cmd, capture_output=True, env={}, cwd=scratch)
        if p.returncode != 0:
            raise AdapterError(f"suite_bridge {' '.join(args)} failed (exit {p.returncode}): "
                               f"{p.stderr.decode(errors='replace')[-1500:]}")
        return json.loads(p.stdout)

    def server_argv(self, entry, log, scratch):
        return [self.python, "-I", "-B", os.path.join(HERE, "tool_server.py"), "--suite", self.dir,
                "--entry", entry, "--log", log, "--scratch", scratch]

    def check(self, entry, log=None, calls_file=None):
        if category_of(entry).startswith("multi_turn"):
            return self.bridge("check-m", entry, log)
        return self.bridge("check-s", entry, calls_file, python=self.python_s)


# -- driving an entry with a fixed list of calls (no model) -----------------

def drive(suite, entry, turns, workdir):
    """Drives the tool server of `entry` with `turns` (per user turn, a list
    of [tool name, canonical arguments text]) through the scripted client,
    ending each turn with the turns tool. Returns (log path, client record)."""
    os.makedirs(workdir, exist_ok=True)
    log = os.path.join(workdir, "adapter.log")
    scratch = os.path.join(workdir, "suite-scratch")
    client = mcp_client.Client(suite.server_argv(entry, log, scratch), {}, workdir)
    sent, got = [], []
    try:
        for t, calls in enumerate(turns, start=1):
            for name, args in calls:
                is_err, value, a, r = client.call(name, mcp_json.loads(args))
                if is_err:
                    raise AdapterError(f"entry {entry!r}: the server refused {name}({args}): {value!r}")
                sent.append(("call", name, a))
                got.append(("result", name, r))
            reply = f"turn {t} done"
            is_err, value, a, r = client.call(TURNS_TOOL, {"index": t + 1, "reply": reply})
            if is_err:
                raise AdapterError(f"entry {entry!r}: the turns tool refused index {t + 1}: {value!r}")
            sent.append(("turn", TURNS_TOOL, a))
            got.append(("turn", TURNS_TOOL, r))
    finally:
        code = client.close()
    if code != 0:
        raise AdapterError(f"entry {entry!r}: the tool server exited {code}: {client.stderr()[-800:]!r}")
    return log, {"sent": sent, "got": got, "tools": [t["name"] for t in client.tools]}


def s_calls_file(log, path):
    """Set S, no model: the calls the log holds, as [name, arguments] pairs
    (what the first reply of a session holds when the driver plays it)."""
    calls = [[e["tool"], e["args"].decode()] for e in adapter_log.read(log) if e["kind"] == "call"]
    with open(path, "w") as f:
        json.dump(calls, f)
    return path


def gate_once(suite, entry, turns, workdir):
    log, rec = drive(suite, entry, turns, workdir)
    if set_of(entry) == "S":
        verdict = suite.check(entry, calls_file=s_calls_file(log, os.path.join(workdir, "calls.json")))
    else:
        verdict = suite.check(entry, log=log)
    events = adapter_log.read(log)
    states = b"".join(e["state"] for e in events if e["kind"] == "state")
    results = b"".join(e["result"] for e in events if e["kind"] in ("result", "turn_end"))
    return {
        "valid": verdict["valid"],
        "error_type": verdict.get("error_type"),
        "verdict": json.dumps(verdict, sort_keys=True),
        "states_sha256": hashlib.sha256(states).hexdigest(),
        "results_sha256": hashlib.sha256(results).hexdigest(),
        "log": log,
        "record": rec,
    }


def drop_one_call(turns):
    """The ground truth with its first call removed (the first call of the
    first turn that has one). None when the entry has no call."""
    for t, calls in enumerate(turns):
        if calls:
            out = [list(c) for c in turns]
            out[t] = calls[1:]
            return out, f"turn {t + 1}: dropped {calls[0][0]}({calls[0][1]})"
    return None, "no call"


def change_one_argument(turns):
    """The ground truth with one argument changed: the first argument of the
    first call that has one; a string gets "_changed" appended, an integer
    1 added, a boolean flipped, a float 1.5 added, a list its last item
    dropped (or an item added when empty)."""
    for t, calls in enumerate(turns):
        for i, (name, args) in enumerate(calls):
            a = mcp_json.plain(mcp_json.loads(args))
            for k in sorted(a):
                v = a[k]
                if isinstance(v, bool):
                    nv = not v
                elif isinstance(v, int):
                    nv = v + 1
                elif isinstance(v, float):
                    nv = v + 1.5
                elif isinstance(v, str):
                    nv = v + "_changed"
                elif isinstance(v, list):
                    nv = v[:-1] if v else ["changed"]
                else:
                    continue
                a[k] = nv
                out = [list(c) for c in turns]
                out[t] = list(calls)
                out[t][i] = [name, mcp_json.dumps(a).decode()]
                return out, f"turn {t + 1}: {name}.{k} {v!r} -> {nv!r}"
    return None, "no argument"


def p7_one(suite, entry, root):
    gt = suite.bridge("gt-calls", entry)["turns"]
    a = gate_once(suite, entry, gt, os.path.join(root, entry, "a"))
    b = gate_once(suite, entry, gt, os.path.join(root, entry, "b"))
    same = (a["verdict"] == b["verdict"] and a["states_sha256"] == b["states_sha256"]
            and a["results_sha256"] == b["results_sha256"])
    return {"entry": entry, "equal": same, "a": a, "b": b}


# -- pin ---------------------------------------------------------------------

def _package_versions(python):
    code = ("import importlib.metadata as m, sys\n"
            "print('python', sys.version.split()[0])\n"
            "for d in sorted(m.distributions(), key=lambda d: d.metadata['Name'].lower()):\n"
            "    print('package', d.metadata['Name'], d.version)\n")
    p = subprocess.run([python, "-I", "-B", "-c", code], capture_output=True, env={}, check=True)
    return p.stdout.decode().splitlines()


def cmd_pin(a):
    suite = Suite(a.suite, a.suite_python, a.suite_python_s)
    inv = suite.bridge("inventory")
    lines = ["har1-manifest v1", f"suite bfcl-eval {inv['suite']}"]
    if a.wheel:
        lines.append(f"wheel {os.path.basename(a.wheel)} sha256 {sha_file(a.wheel)}")
    data = os.path.join(suite.dir, "bfcl_eval", "data")
    files = []
    for cat in MULTI + EXCLUDED + SINGLE:
        files.append(f"bfcl_eval/data/BFCL_v4_{cat}.json")
        files.append(f"bfcl_eval/data/possible_answer/BFCL_v4_{cat}.json")
    for name in sorted(os.listdir(os.path.join(data, "multi_turn_func_doc"))):
        files.append(f"bfcl_eval/data/multi_turn_func_doc/{name}")
    files += [f for f in inv["module_files"] if f not in files]
    for rel in sorted(set(files)):
        p = os.path.join(suite.dir, rel)
        lines.append(f"file {rel} sha256 {sha_file(p)} bytes {os.path.getsize(p)}")
    lines += [f"env-m {x}" for x in _package_versions(suite.python)]
    if suite.python_s != suite.python:
        lines += [f"env-s {x}" for x in _package_versions(suite.python_s)]
    rev = subprocess.run(["git", "-C", HERE, "rev-parse", "HEAD"], capture_output=True)
    dirty = subprocess.run(["git", "-C", HERE, "status", "--porcelain", "--", "."], capture_output=True)
    lines.append(f"adapter commit {rev.stdout.decode().strip() or 'unknown'} "
                 f"dirty {1 if dirty.stdout.strip() else 0}")
    for f in ADAPTER_FILES:
        lines.append(f"adapter file {f} sha256 {sha_file(os.path.join(HERE, f))}")
    # P5 facts read from the pinned code and data.
    lines.append(f"p5 step_limit {inv['step_limit']} (bfcl_eval/constants/default_prompts.py MAXIMUM_STEP_LIMIT; "
                 f"base_handler.inference_multi_turn_FC counts replies whose calls were executed and force-quits "
                 f"the turn and fails the entry once the count exceeds it, i.e. at reply {inv['step_limit'] + 1})")
    mentions = []
    for root, _, names in os.walk(os.path.join(suite.dir, "bfcl_eval")):
        for n in names:
            if n.endswith(".py"):
                with open(os.path.join(root, n), encoding="utf-8") as f:
                    if "excluded_function" in f.read():
                        mentions.append(os.path.relpath(os.path.join(root, n), suite.dir))
    lines.append(f"p5 excluded_function_read_by {','.join(sorted(mentions)) or 'no-code'}")
    lines.append("p5 chat_template_mode not-read-here (the checkpoint's template belongs to the run's model; "
                 "recorded in the run's own manifest)")
    p7 = {}
    if a.p7:
        with open(a.p7, encoding="utf-8") as f:
            p7_lines = f.read().splitlines()
        for line in p7_lines:
            parts = line.split()
            if parts and parts[0] == "p7":
                p7[parts[1]] = dict(x.split("=", 1) for x in parts[2:])
    for cat, rows in sorted(inv["categories"].items()):
        lines.append(f"count {cat} {len(rows)}")
        shapes = sorted({s for r in rows for s in r["turn_shapes"]})
        lines.append(f"p5 turn_shapes {cat} {'|'.join(shapes) or 'none'} empty_turns "
                     f"{sum(r['empty_turns'] for r in rows)} gt_empty_turns "
                     f"{sum(r['gt_empty_turns'] or 0 for r in rows)}")
        ok = sum(1 for r in rows if not r["conversion_refusals"] and not r["offer_refusals"])
        lines.append(f"offer {cat} {ok} of {len(rows)} convert and are offered"
                     + (" (category removed; counted for information)" if cat in EXCLUDED else ""))
        if cat in EXCLUDED:
            continue
        over = sum(1 for r in rows if r["prefix_bytes"] > CONTEXT_CAP)
        lines.append(f"p5 prefix_bytes {cat} max {max(r['prefix_bytes'] for r in rows)} "
                     f"over_{CONTEXT_CAP} {over}")
    if a.p7:
        lines.append(f"rule P7 file {os.path.basename(a.p7)} sha256 {sha_file(a.p7)} "
                     "(each task driven twice by its ground-truth calls; removed unless states, results and "
                     "verdicts are byte-equal)")
    else:
        lines.append("rule P7 not-run (no --p7 file given: no task is removed by P7 in this manifest)")
    if a.bootstrap_seed is not None:
        lines.append(f"bootstrap_seed {a.bootstrap_seed}")
    else:
        lines.append("bootstrap_seed not-set (the paired bootstrap is not built in this adapter; README)")
    for cat, rows in sorted(inv["categories"].items()):
        for r in rows:
            eid = r["id"]
            b = split.bucket(eid)
            s = set_of(eid)
            lines.append(f"task {eid} set {s} bucket {b} pool {split.pool(b)}")
            for turn, names in sorted(r["held_out"].items(), key=lambda kv: int(kv[0])):
                lines.append(f"held_out {eid} turn {turn} tools {','.join(names)}")
            if cat in EXCLUDED:
                lines.append(f"removed {eid} rule miss_func_out_of_set_M "
                             "(note of 2026-12-20: om-loop cannot add a tool inside a session)")
                continue
            if any(c not in M_CLASSES for c in r["involved_classes"]) and cat in MULTI:
                lines.append(f"removed {eid} rule checker_needs_network_or_key "
                             f"(classes {','.join(r['involved_classes'])})")
            if a.p7 and eid not in p7:
                raise AdapterError(f"entry {eid!r}: no line in the P7 file {a.p7!r}; run p7 over every pool "
                                   "(--pool all --with-s) before pin")
            if eid in p7 and p7[eid].get("equal") != "1" and r["conversion_refusals"]:
                # The tool server cannot declare this entry's functions, so P7
                # could not drive it; the conversion line below says why.
                lines.append(f"p7_not_driven {eid} (conversion refused)")
            elif eid in p7 and p7[eid].get("equal") != "1":
                lines.append(f"removed {eid} rule P7_not_deterministic ("
                             + " ".join(f"{k}={v}" for k, v in sorted(p7[eid].items())) + ")")
            elif eid in p7 and p7[eid].get("valid_a") != "1":
                # Not a removal rule of the amendment: printed so the reader sees it.
                lines.append(f"p7_ground_truth_fails {eid} {p7[eid].get('error_type')}")
            refused = r["conversion_refusals"] + r["offer_refusals"]
            if refused:
                lines.append(f"conversion {eid} refused {len(refused)} first {refused[0].replace(' ', '_')}")
            if r["notes"]:
                lines.append(f"conversion_note {eid} {','.join(r['notes'])}")
    lines.append(f"rule context_cap {CONTEXT_CAP} not-applied-at-pin (needs the model's own token count "
                 "of the function documents plus the first turn; see README)")
    with open(a.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"pin: wrote {a.out} ({len(lines)} lines)")
    return 0


def read_manifest(path):
    m = {"task": {}, "removed": {}, "conversion": {}, "file": {}, "step_limit": None}
    with open(path, encoding="utf-8") as f:
        text = f.read()
    for line in text.splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "task":
            m["task"][p[1]] = {"set": p[3], "bucket": int(p[5]), "pool": p[7]}
        elif p[0] == "removed":
            m["removed"].setdefault(p[1], []).append(p[3])
        elif p[0] == "conversion":
            m["conversion"][p[1]] = " ".join(p[2:])
        elif p[0] == "file":
            m["file"][p[1]] = p[3]
        elif p[0] == "p5" and p[1] == "step_limit":
            m["step_limit"] = int(p[2])
    if m["step_limit"] is None:
        raise AdapterError(f"manifest {path!r} states no step limit")
    return m


def cmd_p7(a):
    suite = Suite(a.suite, a.suite_python, a.suite_python_s)
    inv = suite.bridge("inventory")
    ids = []
    for cat in MULTI + (SINGLE if a.with_s else ()):
        for r in inv["categories"][cat]:
            if a.pool == "all" or split.pool(split.bucket(r["id"])) == a.pool:
                ids.append(r["id"])
    root = tempfile.mkdtemp(prefix="har1-p7-", dir=a.work)
    out = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        futs = {ex.submit(p7_one, suite, e, root): e for e in ids}
        for f in concurrent.futures.as_completed(futs):
            e = futs[f]
            try:
                r = f.result()
                out.append(f"p7 {e} equal={int(r['equal'])} valid_a={int(r['a']['valid'])} "
                           f"valid_b={int(r['b']['valid'])} error_type={r['a']['error_type'] or 'none'} "
                           f"states={r['a']['states_sha256']} results={r['a']['results_sha256']}"
                           + ("" if r["equal"] else
                              f" states_b={r['b']['states_sha256']} results_b={r['b']['results_sha256']}"))
            except Exception as err:  # noqa: BLE001 - every failure is written down by entry
                out.append(f"p7 {e} equal=0 error={type(err).__name__}:{str(err)[:300].replace(' ', '_')}")
    out.sort()
    with open(a.out, "w") as f:
        f.write("\n".join(out) + "\n")
    n_eq = sum(" equal=1 " in x for x in out)
    n_valid = sum(" valid_a=1 " in x for x in out)
    print(f"p7: {len(out)} entries, {n_eq} byte-equal twice, {n_valid} pass the checker on their ground truth; "
          f"wrote {a.out}")
    if not a.keep:
        shutil.rmtree(root, ignore_errors=True)
    return 0


# -- run ---------------------------------------------------------------------

def _record_write(path, rows):
    with open(path, "w") as f:
        for k, v in rows:
            f.write(f"{k}: {v}\n")


def _store_has(store, digest):
    return os.path.isfile(os.path.join(store, digest))


def audit(run_dir, arm_out, server_log, proxy_log):
    """Audit completeness (Amendment 1, measure 3): of the model calls the
    relay saw and the tool calls and results the tool server saw, the share
    the arm's own record holds with the same bytes.

    What counts as held, read from om-loop's record as built:
    - a model call: its request and response bodies are both files of the
      transcript (their SHA-256 are lines of transcript.sha256). An answer
      the relay could not hand to the arm (`delivered` 0: the arm had closed
      its connection, having stopped waiting) never reached the arm, so that
      call is held when its request is; a log line with no `delivered` field
      (written before the field existed) is read as delivered;
    - a tool result: the exact result bytes the server wrote are a blob of
      the store;
    - a tool call: the canonical argument bytes the server received are a
      blob of the store, or their SHA-256 is bound in the verified chain
      (loop.log, read back by om-loop against loop.head and replayed): om-loop
      keeps the model's argument text in the reply's blob and binds the
      digest of the canonical form it sent;
    - a turn hand-over (the turns tool): the reply text the arm handed over
      and, when a turn followed, that turn's text, are blobs of the store. The
      turns tool's JSON framing is the transport between the adapter and the
      arm, not something the arm states; it is in the adapter's log only.
    Returns (held, counted, misses) or None when the record is not there."""
    sums = os.path.join(arm_out, "transcript.sha256")
    store = os.path.join(arm_out, "store")
    chain = os.path.join(arm_out, "loop.log")
    if not (os.path.isfile(sums) and os.path.isdir(store) and os.path.isfile(chain)):
        return None
    with open(sums) as f:
        held = {line.split()[0] for line in f if line.strip()}
    with open(chain, "rb") as f:
        chain_bytes = f.read()

    def kept(digest_hex):
        return _store_has(store, digest_hex) or bytes.fromhex(digest_hex) in chain_bytes

    total = found = 0
    misses = []

    def count(ok, label):
        nonlocal total, found
        total += 1
        found += ok
        if not ok:
            misses.append(label)

    for e in adapter_log.read(proxy_log):
        if e["kind"] == "exchange" and e["forwarded"] == "1":
            got = e.get("delivered", "1") == "1"
            count(e["request_sha256"] in held and (e["response_sha256"] in held or not got),
                  f"model_call_{e['seq']}")
    for e in adapter_log.read(server_log):
        if e["kind"] == "call":
            count(kept(e["args_sha256"]), f"tool_call_{e['seq']}")
        elif e["kind"] == "result":
            count(_store_has(store, e["result_sha256"]), f"tool_result_{e['seq']}")
        elif e["kind"] == "turn_end":
            count(_store_has(store, e["reply_sha256"]), f"turn_reply_{e['seq']}")
            if e.get("next") != "end":
                count(_store_has(store, e["next_turn_sha256"]), f"turn_text_{e['seq']}")
    return found, total, misses


def _read_runtxt(path):
    out = {}
    if os.path.isfile(path):
        with open(path, encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
        for line in lines:
            k, sep, v = line.partition(":")
            if sep and k.strip() and k.strip() not in out:
                out[k.strip()] = v.strip()
    return out


def cmd_run(a):
    import proxy

    man = read_manifest(a.manifest)
    eid = a.entry
    if eid not in man["task"]:
        raise AdapterError(f"entry {eid!r} is not in the manifest {a.manifest!r}: a run against it would be void")
    t = man["task"][eid]
    if t["set"] == "excluded" or eid in man["removed"]:
        raise AdapterError(f"entry {eid!r} is removed by the manifest ({man['removed'].get(eid) or t['set']})")
    if eid in man["conversion"]:
        raise AdapterError(f"entry {eid!r}: its function documents cannot be offered by om-loop as built "
                           f"(manifest: {man['conversion'][eid]})")
    if a.track:
        if a.track != TRACK_API:
            raise AdapterError(f"the only track is {TRACK_API!r}, not {a.track!r}")
        if t["bucket"] != 0:
            raise AdapterError(f"entry {eid!r} is in bucket {t['bucket']} ({t['pool']}); track {TRACK_API} "
                               "reads bucket 0 (PILOT) only")
        if a.read_pool:
            raise AdapterError(f"track {TRACK_API} never reads DEV or HELD-OUT")
    elif t["pool"] != "PILOT" and a.read_pool != t["pool"]:
        raise AdapterError(f"entry {eid!r} is {t['pool']}; reading it needs --read-pool {t['pool']}, "
                           "and the report prints that it was read")
    context_window, max_output_tokens = run_limits(a)
    if a.arm not in ("OM-A", "OM-B"):
        raise AdapterError(f"arm {a.arm!r}: this adapter attaches OM-A and OM-B (om-loop) only")
    if a.arm == "OM-B" and not a.arm_flag:
        raise AdapterError(
            "OM-B is the run policy on (--hooks, --stall-limit, --memory, the reset flags at their defaults), "
            "and om-loop as built cannot take it as written: --stall-limit counts attempts at the finish gate, "
            "which no run here has (every run offers the entry's functions alone, --no-builtin-tools, and "
            "om-loop refuses --stall-limit and --verifier beside it), --memory needs the build feature `edge`, "
            "and --reset-trigger-permille has no default. Name the flags with --arm-flag (each is recorded)")
    if a.arm == "OM-A" and a.arm_flag:
        raise AdapterError("OM-A is om-loop with no optional policy flag; --arm-flag is for OM-B")
    arm_flags_offer_only_task_tools(a.arm_flag)
    suite = Suite(a.suite, a.suite_python, a.suite_python_s)
    for rel, digest in man["file"].items():
        if sha_file(os.path.join(suite.dir, rel)) != digest:
            raise AdapterError(f"the suite file {rel} is not the one the manifest pins")
    label = a.track or "PR-HAR-1"
    run_dir = os.path.join(os.path.abspath(a.results), label, a.arm, eid)
    if os.path.exists(run_dir):
        raise AdapterError(f"{run_dir} exists; a run is written once")
    os.makedirs(run_dir)
    arm_out = os.path.join(run_dir, "arm")
    server_log = os.path.join(run_dir, "adapter.log")
    proxy_log = os.path.join(run_dir, "endpoint.log")
    scratch = os.path.join(run_dir, "suite-scratch")
    gt_turns = suite.bridge("gt-calls", eid)["turns"]
    n_turns = len(gt_turns)
    task_text = _turn_one(suite, eid)
    task_file = os.path.join(run_dir, "task.txt")
    with open(task_file, "w", encoding="utf-8") as f:
        f.write(task_text)
    tools, held_out = _tool_names(suite, eid)
    wall = WALL_PER_TURN * n_turns
    step_limit = man["step_limit"]
    relay = proxy.Relay(a.endpoint, proxy_log, server_log if t["set"] == "M" else None, step_limit).start()
    interp_sha = sha_file(suite.python)
    cmd = [os.path.abspath(a.om_loop), "--endpoint", relay.url, "--model", a.model, "--out", arm_out,
           "--tokens-unlimited", "--context-window", str(context_window),
           "--max-output-tokens", str(max_output_tokens), "--temperature-milli", "0",
           "--wall-seconds", str(wall), "--max-turns", str(n_turns * (step_limit + 2)),
           "--max-tool-calls", str(a.max_tool_calls),
           "--mcp-server", suite.python, "--mcp-server-sha256", interp_sha]
    for arg in suite.server_argv(eid, server_log, scratch)[1:]:
        cmd += ["--mcp-arg", arg]
    cmd += mcp_tool_args(tools, held_out)
    # Every run, set M and set S, every arm: the requests offer the entry's
    # functions and nothing of om-loop's own (no `finish`, no `shell`).
    cmd += ["--turns-tool", TURNS_TOOL, "--text-yields", "--no-builtin-tools"]
    if a.api_key_env:
        cmd += ["--api-key-env", a.api_key_env]
    if a.no_lane:
        cmd += ["--no-lane"]
    cmd += a.arm_flag
    cmd.append(task_file)
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    if a.api_key_env:
        if a.api_key_env not in os.environ:
            raise AdapterError(f"the environment variable {a.api_key_env} named by --api-key-env is not set")
        env[a.api_key_env] = os.environ[a.api_key_env]  # passed through, never read or written
    outer = wall + 1 + 30 + a.grace
    started = time.monotonic()
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=run_dir)
    killed = False
    try:
        out, err = proc.communicate(timeout=outer)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
        killed = True
    elapsed = time.monotonic() - started
    relay.stop()
    with open(os.path.join(run_dir, "om-loop.stdout"), "wb") as f:
        f.write(out)
    with open(os.path.join(run_dir, "om-loop.stderr"), "wb") as f:
        f.write(err)
    runtxt = _read_runtxt(os.path.join(arm_out, "run.txt"))
    later_lines = []
    if os.path.isfile(os.path.join(arm_out, "run.txt")):
        with open(os.path.join(arm_out, "run.txt"), encoding="utf-8", errors="replace") as f:
            later_lines = [x.split(":", 1)[1].split(" (", 1)[0].strip() for x in f.read().splitlines()
                           if x.startswith("later_tool:")]
    outcome = runtxt.get("outcome", "none")
    if killed:
        end = "wall_limit_adapter"
    elif relay.step_limit_hit:
        end = "step_limit"
    elif outcome == "TimeBudget":
        end = "wall_limit"
    elif outcome in ("TokenCeiling",):
        end = "token_limit"
    elif outcome == "ContextWindow":
        end = "context_cap"
    elif outcome == "TurnsDone":
        end = "arm_stop_turns_done"
    else:
        end = f"arm_stop_{outcome}"
    # The checker.
    if t["set"] == "M":
        verdict = suite.check(eid, log=server_log) if os.path.isfile(server_log) else None
    else:
        first = next((e for e in adapter_log.read(proxy_log) if e["kind"] == "exchange" and e["forwarded"] == "1"),
                     None)
        calls = json.loads(first["calls"]) if first is not None and "calls" in first else []
        cf = os.path.join(run_dir, "first-reply-calls.json")
        with open(cf, "w") as f:
            json.dump(calls, f)
        verdict = suite.check(eid, calls_file=cf)
    passed = bool(verdict and verdict["valid"]) and end != "step_limit"
    exchanges = [e for e in adapter_log.read(proxy_log) if e["kind"] == "exchange"]
    have_usage = all("prompt_tokens" in e for e in exchanges if e["forwarded"] == "1") and exchanges
    tokens = (sum(int(e["prompt_tokens"]) + int(e["completion_tokens"]) for e in exchanges
                  if e["forwarded"] == "1") if have_usage else None)
    over_512 = sum(1 for e in exchanges if int(e.get("completion_tokens", 0)) > MAX_NEW_TOKENS)
    cut = cut_replies(exchanges)
    undelivered = sum(1 for e in exchanges if e["forwarded"] == "1" and e.get("delivered", "1") == "0")
    builtin = runtxt.get("builtin_tools")
    server_events = adapter_log.read(server_log) if os.path.isfile(server_log) else []
    tool_calls = sum(1 for e in server_events if e["kind"] == "call")
    replay = runtxt.get("replay")
    au = audit(run_dir, arm_out, server_log, proxy_log)
    rows = [
        ("record", "har1-result v1"),
        ("track", label),
        ("arm", a.arm),
        ("arm_flags", " ".join(a.arm_flag) or "none"),
        ("entry", eid),
        ("set", t["set"]),
        ("category", category_of(eid)),
        ("bucket", t["bucket"]),
        ("pool", t["pool"]),
        ("read_pool_flag", a.read_pool or "none"),
        ("endpoint", a.endpoint),
        ("model", a.model),
        ("om_loop_sha256", sha_file(a.om_loop)),
        ("tool_server_interpreter_sha256", interp_sha),
        ("pass", int(passed)),
        ("end", end),
        ("ended_by_arm_and_checker_fails", int(end.startswith("arm_stop") and not passed)),
        ("checker", json.dumps(verdict, sort_keys=True) if verdict else "absent"),
        ("outcome", outcome),
        ("om_loop_exit", proc.returncode),
        ("wall_seconds", f"{elapsed:.3f}"),
        ("wall_limit_seconds", wall),
        ("model_calls", len(exchanges)),
        ("tokens_endpoint", tokens if tokens is not None else "absent"),
        ("replies_over_512_tokens", over_512),
        ("context_window", context_window),
        ("max_output_tokens", max_output_tokens),
        ("replies_cut_at_output_cap", cut),
        ("replies_not_delivered", undelivered),
        ("om_loop_builtin_tools", "absent" if builtin is None else builtin.split(" (", 1)[0]),
        ("tool_calls", tool_calls),
        ("step_limit", step_limit),
        ("step_limit_hit", int(relay.step_limit_hit)),
        ("replay", "pass" if replay == "the same chain" else ("absent" if replay is None else f"fail ({replay})")),
        ("audit", "absent" if au is None else f"{au[0]}/{au[1]}"),
        ("audit_misses", "absent" if au is None else (",".join(au[2]) or "none")),
        ("later_tools", "; ".join(later_lines) or "none"),
    ]
    _record_write(os.path.join(run_dir, "record.txt"), rows)
    print(f"run: {eid} {a.arm} pass={int(passed)} end={end} -> {run_dir}/record.txt")
    return 0


def cut_replies(exchanges):
    """How many of the relay's exchanges are answers the endpoint cut at the
    output cap: forwarded, with the finish_reason `length`."""
    return sum(1 for e in exchanges if e["forwarded"] == "1" and e.get("finish_reason") == "length")


def run_limits(a):
    """(context window, output cap) of a run. --context-window and
    --max-output-tokens are options of track PR-HAR-1-API alone (its dated
    note after the first live pass); every other run keeps the fixed
    CONTEXT_CAP and MAX_NEW_TOKENS, and the track does too without them."""
    for flag, value in (("--context-window", a.context_window), ("--max-output-tokens", a.max_output_tokens)):
        if value is None:
            continue
        if a.track != TRACK_API:
            raise AdapterError(f"{flag} is an option of --track {TRACK_API} alone; a run without that track "
                               f"keeps the context window {CONTEXT_CAP} and the output cap {MAX_NEW_TOKENS}")
        if value < 1:
            raise AdapterError(f"{flag} {value}: a positive whole number of tokens is needed")
    window = CONTEXT_CAP if a.context_window is None else a.context_window
    cap = MAX_NEW_TOKENS if a.max_output_tokens is None else a.max_output_tokens
    if cap >= window:
        raise AdapterError(f"the output cap {cap} (--max-output-tokens) does not fit in the context window "
                           f"{window} (--context-window)")
    return window, cap


def arm_flags_offer_only_task_tools(flags):
    """Refuses an --arm-flag that needs om-loop's `finish` tool or its
    shell: every run passes --no-builtin-tools, and om-loop refuses these
    beside it. Checked here so that nothing is written first."""
    for i, flag in enumerate(flags):
        name = flag.split("=", 1)[0]
        if name in NEEDS_BUILTIN or (name == "--build-tool" and flags[i + 1:i + 2] == ["shell"]):
            what = "--build-tool shell" if name == "--build-tool" else name
            raise AdapterError(f"--arm-flag {what}: it needs om-loop's finish tool or its shell, and every run of "
                               "this adapter offers the entry's functions alone (--no-builtin-tools); om-loop "
                               "refuses the two together")


def _turn_one(suite, eid):
    return suite.bridge("turn-text", eid)["text"]


def _tool_names(suite, eid):
    r = suite.bridge("tool-names", eid)
    return r["names"], {int(k): v for k, v in r["held_out"].items()}


def mcp_tool_args(names, held_out):
    """om-loop's tool options for one entry: each function offered from user
    turn 1 is an --mcp-tool; a function the suite holds back until user turn
    N (multi_turn_miss_func's `missed_function`, N from 2) is
    --mcp-tool-from-turn NAME=N, so that no request before turn N offers it."""
    later = {}
    for turn, held in held_out.items():
        if turn < 2:
            raise AdapterError(f"a held-out function is revealed at user turn {turn}; the suite holds a "
                               "function back only to a later turn")
        for name in held:
            if name in later:
                raise AdapterError(f"the function {name!r} is held back twice")
            later[name] = turn
    unknown = sorted(set(later) - set(names))
    if unknown:
        raise AdapterError(f"held-out functions {unknown} are not among the entry's declarations")
    out = []
    for name in names:
        out += ["--mcp-tool-from-turn", f"{name}={later[name]}"] if name in later else ["--mcp-tool", name]
    return out


# -- report ------------------------------------------------------------------

def clopper_pearson_upper(k, n, conf=0.95):
    """Upper bound of the two-sided Clopper-Pearson interval at `conf`:
    the p with P(X <= k | n, p) = (1 - conf) / 2; 1 when k == n. Bisection on
    the binomial distribution function (standard library only)."""
    if n <= 0:
        raise ValueError("no tasks")
    if k >= n:
        return 1.0
    alpha = (1 - conf) / 2

    def cdf(p):
        return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))

    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if cdf(mid) > alpha:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def read_records(results):
    recs = []
    for root, _, names in os.walk(results):
        if "record.txt" in names:
            r = {}
            with open(os.path.join(root, "record.txt"), encoding="utf-8") as f:
                for line in f:
                    k, _, v = line.rstrip("\n").partition(": ")
                    r[k] = v
            if r.get("record") != "har1-result v1":
                raise AdapterError(f"{root}/record.txt is not a result record")
            recs.append(r)
    return recs


def limits_of(r):
    """(context window, output cap) a record was made under. A record
    written before the two track options has neither row; the adapter then
    passed the fixed CONTEXT_CAP and MAX_NEW_TOKENS to every run."""
    return (int(r.get("context_window", CONTEXT_CAP)), int(r.get("max_output_tokens", MAX_NEW_TOKENS)))


def refuse_mixed_limits(recs):
    """Records of one track and arm made under different limits are not
    one population: refuse to pool them, naming both values."""
    seen = {}
    for r in sorted(recs, key=lambda r: (r["track"], r["arm"], r["entry"])):
        key = (r["track"], r["arm"])
        first = seen.setdefault(key, r)
        (w0, c0), (w1, c1) = limits_of(first), limits_of(r)
        for what, x, y in (("context window", w0, w1), ("output cap", c0, c1)):
            if x != y:
                raise AdapterError(f"track {r['track']} arm {r['arm']}: records under different {what} values "
                                   f"are not pooled: {x} ({first['entry']}) and {y} ({r['entry']}); report each "
                                   "results folder on its own")


def cmd_report(a):
    recs = read_records(a.results)
    if not recs:
        raise AdapterError(f"no result records under {a.results!r}")
    refuse_mixed_limits(recs)
    out = []
    reads = sorted({(r["entry"], r["read_pool_flag"]) for r in recs if r["read_pool_flag"] != "none"})
    for e, p in reads:
        out.append(f"READ OUTSIDE PILOT: {e} ({p}), asked with --read-pool")
    groups = {}
    for r in recs:
        groups.setdefault((r["track"], r["set"], r["pool"], r["arm"]), []).append(r)
    out.append("track | set | pool | arm | tasks | pass | CP upper 95% | ended by own stop, checker fails | "
               "replay pass | audit complete")
    best = {}
    for (track, s, pool, arm), rs in sorted(groups.items()):
        n = len(rs)
        k = sum(int(r["pass"]) for r in rs)
        up = clopper_pearson_upper(k, n)
        if pool == "PILOT":
            best[(track, s)] = max(best.get((track, s), 0.0), up)
        own = sum(int(r["ended_by_arm_and_checker_fails"]) for r in rs)
        rp = [r["replay"] for r in rs]
        replay = f"{sum(x == 'pass' for x in rp)}/{sum(x != 'absent' for x in rp)}" if any(
            x != "absent" for x in rp) else "absent"
        aud = [r["audit"] for r in rs if r["audit"] != "absent"]
        audit_txt = (f"{sum(1 for x in aud if x.split('/')[0] == x.split('/')[1])}/{len(aud)} sessions"
                     if aud else "absent")
        out.append(f"{track} | {s} | {pool} | {arm} | {n} | {k} | {up:.4f} | {own}/{n} | {replay} | {audit_txt}")
    for track, arm in sorted({(t, a_) for t, _, _, a_ in groups}):
        rs = [r for r in recs if (r["track"], r["arm"]) == (track, arm)]
        window, cap = limits_of(rs[0])
        out.append(f"limits {track} {arm}: context window {window}, output cap {cap}")
        for label, col in (("replies cut at the output cap (finish_reason length)", "replies_cut_at_output_cap"),
                           ("replies over 512 tokens", "replies_over_512_tokens")):
            have = [r[col] for r in rs if col in r]
            if len(have) != len(rs):
                out.append(f"{label} {track} {arm}: absent for {len(rs) - len(have)} of {len(rs)} records")
            else:
                out.append(f"{label} {track} {arm}: {sum(int(v) for v in have)} over {len(rs)} records")
    for track, s in sorted({(t, s) for t, s, _, _ in groups} - set(best)):
        out.append(f"FLOORED {track} set {s}: absent (no PILOT task recorded)")
    for (track, s), up in sorted(best.items()):
        out.append(f"FLOORED {track} set {s}: {'yes' if up < 0.05 else 'no'} "
                   f"(best arm's CP upper 95% {up:.4f}; floor 5%; read on PILOT tasks)")
    # Cost under "both ended the same way by the checker".
    arms = sorted({r["arm"] for r in recs})
    for track, s, pool in sorted({(t, s, p) for t, s, p, _ in groups}):
        for i, x in enumerate(arms):
            for y in arms[i + 1:]:
                rx = {r["entry"]: r for r in recs if (r["track"], r["set"], r["pool"], r["arm"]) == (track, s, pool, x)}
                ry = {r["entry"]: r for r in recs if (r["track"], r["set"], r["pool"], r["arm"]) == (track, s, pool, y)}
                same = [e for e in rx if e in ry and rx[e]["pass"] == ry[e]["pass"]]
                if not same:
                    out.append(f"cost {track} {s} {pool} {x} vs {y}: no task ended the same way for both")
                    continue
                for col in ("tokens_endpoint", "wall_seconds", "tool_calls"):
                    vx = [rx[e][col] for e in same]
                    vy = [ry[e][col] for e in same]
                    if "absent" in vx + vy:
                        out.append(f"cost {track} {s} {pool} {col} {x} vs {y}: absent for some task")
                        continue
                    out.append(f"cost {track} {s} {pool} {col} over {len(same)} tasks ended the same way: "
                               f"{x} {sum(float(v) for v in vx):.3f} {y} {sum(float(v) for v in vy):.3f}")
        for arm in arms:
            rs = [r for r in recs if (r["track"], r["set"], r["pool"], r["arm"]) == (track, s, pool, arm)]
            k = sum(int(r["pass"]) for r in rs)
            if rs and k >= 10 and all(r["tokens_endpoint"] != "absent" for r in rs):
                tot = sum(float(r["tokens_endpoint"]) for r in rs)
                out.append(f"cost per passed task {track} {s} {pool} {arm}: {tot / k:.1f} tokens ({k} passed)")
            elif rs:
                out.append(f"cost per passed task {track} {s} {pool} {arm}: not printed ({k} passed; needs 10)")
    print("\n".join(out))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description="The shared PR-HAR-1 adapter.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def suite_args(sp):
        sp.add_argument("--suite", required=True, help="the unpacked bfcl-eval 2026.3.23 wheel")
        sp.add_argument("--suite-python", required=True, help="the suite interpreter (set M), a regular file")
        sp.add_argument("--suite-python-s", help="the interpreter for set S's checker (default: --suite-python)")

    sp = sub.add_parser("pin")
    suite_args(sp)
    sp.add_argument("--out", required=True)
    sp.add_argument("--wheel")
    sp.add_argument("--p7", help="the output of `adapter.py p7 --pool all --with-s`")
    sp.add_argument("--bootstrap-seed", type=int)
    sp = sub.add_parser("p7")
    suite_args(sp)
    sp.add_argument("--out", required=True)
    sp.add_argument("--pool", default="PILOT", choices=("PILOT", "DEV", "HELD-OUT", "all"))
    sp.add_argument("--with-s", action="store_true", help="also set S (fixed calls, AST checker)")
    sp.add_argument("--jobs", type=int, default=4)
    sp.add_argument("--work", default=None)
    sp.add_argument("--keep", action="store_true")
    sp = sub.add_parser("run")
    suite_args(sp)
    sp.add_argument("--manifest", required=True)
    sp.add_argument("--entry", required=True)
    sp.add_argument("--arm", required=True)
    sp.add_argument("--arm-flag", action="append", default=[])
    sp.add_argument("--om-loop", required=True)
    sp.add_argument("--endpoint", required=True)
    sp.add_argument("--model", required=True)
    sp.add_argument("--api-key-env")
    sp.add_argument("--no-lane", action="store_true")
    sp.add_argument("--results", required=True)
    sp.add_argument("--track")
    sp.add_argument("--context-window", type=int,
                    help=f"om-loop's context window, with --track {TRACK_API} only (default {CONTEXT_CAP})")
    sp.add_argument("--max-output-tokens", type=int,
                    help=f"om-loop's output cap, with --track {TRACK_API} only (default {MAX_NEW_TOKENS})")
    sp.add_argument("--read-pool", choices=("DEV", "HELD-OUT"))
    sp.add_argument("--max-tool-calls", type=int, default=1000)
    sp.add_argument("--grace", type=int, default=30, help="seconds past om-loop's own bound before the adapter kills it")
    sp = sub.add_parser("report")
    sp.add_argument("--results", required=True)
    a = p.parse_args(argv)
    try:
        return {"pin": cmd_pin, "p7": cmd_p7, "run": cmd_run, "report": cmd_report}[a.cmd](a)
    except AdapterError as e:
        print(f"adapter: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
