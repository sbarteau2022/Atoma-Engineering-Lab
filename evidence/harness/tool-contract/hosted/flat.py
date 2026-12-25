#!/usr/bin/env python3
"""Asks for work plans as three flat tools whose name is the kind (PREREG-4.txt).

usage: flat.py EXCHANGES OM_LOOP OUT    EXCHANGES is the run folder of `om-server relay`
       flat.py --self-test

Provenance: written in this repository (2026-12-25). No source file is carried.
"""
import concurrent.futures as cf, hashlib, json, random, subprocess, sys, tempfile, time, urllib.error, urllib.request

URL = "https://integrate.api.nvidia.com/v1/chat/completions"
PLANS = ("work", "look", "edit", "change")
RULES = """To look or to change files, call one of three tools. Each member is plain text, written as it is.

`look` runs one to four scripts that only read, all at once, and shows what each prints. A script passes when it exits 0 and prints something. It cannot change the workspace. Look first: the `find` of an edit must be text you have seen.
`edit` replaces one text in one file, then runs a check. It passes when `find` occurs exactly once in the file. An empty `find` makes a new file.
`change` runs a script that changes files, then runs a check. It passes when the script exits 0 and changes a file in `scope`. What it changes outside `scope` is dropped.
An edit or a change works in a copy of the workspace and is put in place if its check passes; if not, the workspace stays as it was.
- The check passes when it exits 0 and prints the text of `expect`, if you give one. It runs in a clean copy that holds only what was changed, and must not change that. Let it print everything: a check whose output is cut by a last tail, head or grep is refused. A report shows the start and the end of a long output, and ../plan/N/S.T.out holds all of it (plan N, solution S, step T).
- The check is also run on the workspace as it is now, and must not pass there: a check that passes without the change proves nothing.
A check that ran before on the same files is not run again: the report gives that result and names its run. To run it once more, change its script.
"""


def tool(name, says, members, required):
    props = {k: {"type": "string", "maxLength": n, "description": d} for k, n, d in members}
    return {"type": "function", "function": {"name": name, "description": says, "parameters": {
        "type": "object", "properties": props, "required": required, "additionalProperties": False}}}


CHECK = [("check", 16384, "a bash script that passes only with the change; its output is not cut"),
         ("expect", 256, "a text the check must print; leave it out if the exit code decides")]
FLAT = [
    tool("look", "Run one to four scripts that only read.",
         [("run", 16384, "a bash script")] + [(f"run_{i}", 16384, "one more bash script; leave it out if not needed") for i in (2, 3, 4)], ["run"]),
    tool("edit", "Replace one text in one file, then check.",
         [("path", 256, "the file, relative to the workspace"), ("find", 16384, "text that occurs once in the file; empty to make a new file"),
          ("put", 16384, "what replaces it")] + CHECK, ["path", "find", "put", "check"]),
    tool("change", "Run a script that changes files, then check.",
         [("scope", 8192, "the files or directories it may change, one path a line"), ("run", 16384, "a bash script")] + CHECK, ["scope", "run", "check"]),
]


def misfit(args, schema):
    """What a call's arguments break of its tool's schema, one level deep; None if nothing."""
    if not isinstance(args, dict):
        return "the arguments are not an object"
    for k in schema["required"]:
        if k not in args:
            return f"{k} is missing"
    for k, v in args.items():
        p = schema["properties"].get(k)
        if p is None:
            return f"{k} is not a member"
        if p["type"] == "string" and not isinstance(v, str):
            return f"{k} is not a text"
        if p["type"] == "string" and len(v.encode()) > p.get("maxLength", 1 << 30):
            return f"{k} is too long"
        if p["type"] == "integer" and (type(v) is not int or not p["minimum"] <= v <= p["maximum"]):
            return f"{k} is not a number in its range"
    return None


def plan(name, a):
    """The WorkPlan of a flat call: its form is added, its content is the model's."""
    if name == "look":
        runs = [a[k] for k in ("run", "run_2", "run_3", "run_4") if k in a]
        return {"order": "parallel", "scope": [], "solutions": [{"steps": [{"kind": "read", "run": r}]} for r in runs]}
    check = {"kind": "check", "run": a["check"], "expect": [a["expect"]] if "expect" in a else []}
    if name == "edit":
        scope, step = [a["path"]], {"kind": "edit", "path": a["path"], "find": a["find"], "put": a["put"]}
    else:
        scope, step = a["scope"].strip("\n").split("\n"), {"kind": "change", "run": a["run"]}
    return {"order": "one_at_a_time", "scope": scope, "solutions": [{"steps": [step, check]}]}


def flat_call(work):
    """An earlier plan of reads as a call of `look`."""
    steps = [s for x in work["solutions"] for s in x["steps"]]
    assert 1 <= len(steps) <= 4 and all(s["kind"] == "read" for s in steps), work
    return {("run" if i == 0 else f"run_{i + 1}"): s["run"] for i, s in enumerate(steps)}


def without_refusals(messages):
    out = []
    for m in messages:
        if m["role"] == "user" and str(m["content"]).startswith("Not run: a call did not typecheck."):
            assert out[-1]["role"] == "assistant" and not out[-1].get("tool_calls"), out[-1]
            out.pop()
        else:
            out.append(m)
    return out


def in_flat(ask):
    ask = json.loads(json.dumps(ask))
    ask["tools"] = [t for t in ask["tools"] if t["function"]["name"] != "work"] + FLAT
    first = ask["messages"][0]
    a, b = "A call of the tool `work` is a WorkPlan:", "Scripts run under bash"
    text = first["content"]
    assert text.count(a) == 1 and text.count(b) == 1
    first["content"] = text[:text.index(a)].replace("the paths in your plans", "the paths in your calls") + RULES + text[text.index(b):]
    for m in ask["messages"]:
        for c in m.get("tool_calls") or []:
            if c["function"]["name"] == "work":
                c["function"] = {"name": "look", "arguments": json.dumps(flat_call(json.loads(c["function"]["arguments"])))}
    return ask


def judge(name, raw, tools):
    """None if the call is accepted, else why not."""
    schema = {t["function"]["name"]: t["function"]["parameters"] for t in tools}.get(name)
    if schema is None:
        return "no such tool"
    try:
        args = json.loads(raw)
    except ValueError:
        return "the arguments are not JSON"
    if name != "work":
        why = misfit(args, schema)
        if why or name not in PLANS:
            return why
        args = plan(name, args)
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl") as f:
        f.write(json.dumps(args) + "\n")
        f.flush()
        told = subprocess.run([om_loop, "call", "check", f.name], capture_output=True, text=True)
    line = told.stdout.strip()
    if line.startswith("typed"):
        return None
    assert line.startswith("untyped"), (line, told.stderr)
    return line[len("untyped "):]


def send(job):
    n, arm, turn = job
    ask = asks[n] if arm == "json" else in_flat(asks[n])
    ask = {**ask, "max_tokens": 16384, "temperature": 0.0 if turn == 1 else 0.7}
    for wait in (5, 15, 30, 60, None):
        try:
            r = urllib.request.Request(URL, json.dumps(ask).encode(), {"Content-Type": "application/json", "Authorization": "Bearer none"})
            with urllib.request.urlopen(r, timeout=400) as f:
                reply = json.load(f)
            break
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if wait is None:
                return job, "no reply", [], str(e)
            time.sleep(wait)
    got = reply["choices"][0]
    calls = [(c["function"]["name"], judge(c["function"]["name"], c["function"]["arguments"], ask["tools"])) for c in got["message"].get("tool_calls") or []]
    return job, "calls" if calls else "cut" if got["finish_reason"] == "length" else "no call", calls, reply


def interval(rows):
    """95% of the share accepted, drawing requests with replacement. rows: request -> [accepted, ...]"""
    rng, keys, seen = random.Random(1), sorted(rows), []
    for _ in range(4000):
        got = [x for k in rng.choices(keys, k=len(keys)) for x in rows[k]]
        seen.append(sum(got) / len(got))
    seen.sort()
    return seen[100], seen[3899]


def self_test():
    a = {"path": "a.rs", "find": "x", "put": "y", "check": "z"}
    p = plan("edit", a)
    assert p["scope"] == ["a.rs"] and [s["kind"] for s in p["solutions"][0]["steps"]] == ["edit", "check"]
    by = {t["function"]["name"]: t["function"]["parameters"] for t in FLAT}
    assert misfit(a, by["edit"]) is None and misfit({"path": "a"}, by["edit"]) == "find is missing"
    assert misfit({"run": "x", "scope": "a"}, by["look"]) == "scope is not a member"
    assert misfit({"run": ["x"]}, by["look"]) == "run is not a text"
    two = {"run": "ls", "run_2": "cat a"}
    assert flat_call(plan("look", two)) == two
    no = {"role": "user", "content": "Not run: a call did not typecheck.\n- x"}
    assert without_refusals([{"role": "user", "content": "q"}, {"role": "assistant", "content": ""}, no]) == [{"role": "user", "content": "q"}]


self_test()
if sys.argv[1:] != ["--self-test"]:
    exchanges, om_loop, out = sys.argv[1:4]
    read = {}
    for n in range(1, 80):
        with open(f"{exchanges}/{n:06}.forwarded.json", "rb") as f:
            read[n] = f.read()
    now = json.loads(read[30])
    asks, had = {}, set()
    for n in read:
        ask = json.loads(read[n])
        ask["tools"], ask["messages"] = now["tools"], [now["messages"][0]] + without_refusals(ask["messages"][1:])
        key = json.dumps([{k: v for k, v in m.items() if k != "tool_calls"} | {"calls": [c["function"] for c in m.get("tool_calls") or []]}
                          for m in ask["messages"]], sort_keys=True)
        if key not in had:
            had.add(key)
            asks[n] = ask
    # The gate itself, asked once each way before it judges anything.
    ok = {"path": "a.rs", "find": "x", "put": "y", "check": "z"}
    assert judge("edit", json.dumps(ok), FLAT) is None
    assert "cuts what the check prints" in judge("edit", json.dumps({**ok, "check": "z | head"}), FLAT)
    jobs = [(n, a, t) for t in (1, 2, 3) for n in asks for a in ("json", "flat")]
    with cf.ThreadPoolExecutor(16) as pool:
        done = sorted(pool.map(send, jobs), key=lambda d: d[0])
    with open(out + ".raw.jsonl", "w") as f:
        for row in done:
            print(json.dumps(row), file=f)
    with open(out, "w") as f:
        for n in asks:
            print("request", n, "sha256", hashlib.sha256(read[n]).hexdigest(), file=f)
        for (n, a, t), what, calls, _ in done:
            print(n, a, t, what, "|", "; ".join(f"{name}: {'accepted' if why is None else 'refused ' + why[:150]}" for name, why in calls), file=f)
        for a in ("json", "flat"):
            mine = [d for d in done if d[0][1] == a]
            print("total", a, "replies", {w: sum(d[1] == w for d in mine) for w in ("calls", "no call", "cut", "no reply")}, file=f)
            for part, held in (("1-29", lambda n: n < 30), ("30-79", lambda n: n >= 30), ("all", lambda n: True)):
                for kind, of in (("plans", lambda x: x in PLANS), ("every call", lambda x: True)):
                    rows = {}
                    for (n, _, _), _, calls, _ in mine:
                        got = [why is None for name, why in calls if of(name) and held(n)]
                        if got:
                            rows.setdefault(n, []).extend(got)
                    flat = [x for v in rows.values() for x in v]
                    lo, hi = interval(rows) if rows else (0, 1)
                    print("total", a, part, kind, f"{sum(flat)} of {len(flat)} accepted, {len(rows)} requests, 95% {lo:.3f} to {hi:.3f}", file=f)
