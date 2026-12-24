#!/usr/bin/env python3
"""Asks for a work plan in a form without JSON (PREREG.txt).

usage: ask.py EXCHANGES OM_LOOP OUT [ARM...]    EXCHANGES is the run folder of `om-server relay`
       ask.py --self-test

Provenance: written in this repository (2026-12-24). No source file is carried.
"""
import concurrent.futures as cf, hashlib, json, re, subprocess, sys, tempfile, time, urllib.error, urllib.request

URL = "https://integrate.api.nvidia.com/v1/chat/completions"
REQUESTS = [35, 36, 47, 48, 57, 58, 61, 62, 63, 71, 72]
FORM = r"""Use the tools by writing calls. There are three, given here as TypeScript types.

/** Run a work plan. A call has 600 seconds, shared evenly by its solutions and the runs of their checks before and after. */
type work = WorkPlan;
/** Read a file of the workspace, by its path relative to the workspace root. The lines count from 1; leave them out for the whole file. */
type file_read = { path: string, first?: number, last?: number };
/** End the task. Call it alone, after you have seen the results you need. Each call is an attempt at the check; if the check finds faults you are shown them and the task goes on. `answers` is the number of the attempt this one answers, 0 for the first; `cause` is what made that one fail and `changes` what this one does differently. */
type finish = { answers: number, cause: string, changes: string, summary?: string };

Each reply ends with one call, in this form: the tool's name as a tag, and inside it a tag for each member. Every text stands as it is between its two lines: nothing is escaped and nothing is quoted. A list writes its tag once for each item, and an empty list writes none.

<file_read>
<path>
src/lib.rs
</path>
</file_read>

A plan writes `solutions` once for each solution, with its steps in order:

<work>
<order>
one_at_a_time
</order>
<scope>
src/lib.rs
</scope>
<solutions>
<read>
grep -n "a\|b" src/lib.rs
</read>
<edit>
<path>
src/lib.rs
</path>
<find>
the text to replace
</find>
<put>
the new text
</put>
</edit>
<change>
a script that changes files
</change>
<check>
<run>
a script
</run>
<expect>
a text it must print
</expect>
</check>
</solutions>
</work>
"""
GRAMMAR = r'''
root ::= work | fread | finish
work ::= "<work>\n<order>\n" ("one_at_a_time" | "parallel") "\n</order>\n" scope* sol sol? sol? sol? "</work>"
scope ::= "<scope>\n" [^<\n] [^\n]* "\n</scope>\n"
sol ::= "<solutions>\n" step step? step? step? step? step? step? step? "</solutions>\n"
step ::= "<read>\n" text "\n</read>\n" | "<change>\n" text "\n</change>\n" | edit | check
edit ::= "<edit>\n<path>\n" [^<\n] [^\n]* "\n</path>\n<find>\n" text "\n</find>\n<put>\n" text "\n</put>\n</edit>\n"
check ::= "<check>\n<run>\n" text "\n</run>\n" expect* "</check>\n"
expect ::= "<expect>\n" text "\n</expect>\n"
fread ::= "<file_read>\n<path>\n" [^<\n] [^\n]* "\n</path>\n" first? last? "</file_read>"
first ::= "<first>\n" num "\n</first>\n"
last ::= "<last>\n" num "\n</last>\n"
finish ::= "<finish>\n<answers>\n" num "\n</answers>\n<cause>\n" text "\n</cause>\n<changes>\n" text "\n</changes>\n" summary? "</finish>"
summary ::= "<summary>\n" text "\n</summary>\n"
num ::= "0" | [1-9] [0-9]? [0-9]? [0-9]? [0-9]? [0-9]?
text ::= line ("\n" line)*
line ::= "" | [^<\n] [^\n]* | "<" | "<" [^/\n] [^\n]*
'''
# The second round (PREREG-2.txt): the two kinds of plan are two arms.
KINDS = GRAMMAR.replace(GRAMMAR[GRAMMAR.index("work ::="):GRAMMAR.index("scope ::=")], r'''work ::= "<work>\n<order>\n" ("one_at_a_time" | "parallel") "\n</order>\n" (looks | changes) "</work>"
looks ::= look look? look? look?
look ::= "<solutions>\n" seen seen? seen? seen? seen? seen? seen? seen? "</solutions>\n"
seen ::= "<read>\n" text "\n</read>\n" | check
changes ::= scope scope* fix fix? fix? fix?
fix ::= "<solutions>\n" step step? step? step? step? step? step? check "</solutions>\n"
''').replace(GRAMMAR[GRAMMAR.index("sol ::="):GRAMMAR.index("step ::=")], "")

# The third round (PREREG-3.txt): one text in the model's own call.
PLAN = r"""A call of the tool `work` has one argument, `plan`: a WorkPlan written in the form below, not as JSON. Every text stands as it is between its two lines: nothing is escaped and nothing is quoted. A list writes its tag once for each item, and an empty list writes none. `solutions` is written once for each solution, with its steps in order.

A plan that looks:

<order>
parallel
</order>
<solutions>
<read>
grep -n "a\|b" src/lib.rs | head -40
</read>
<check>
<run>
a script
</run>
<expect>
a text it must print
</expect>
</check>
</solutions>

A plan that changes files:

<order>
one_at_a_time
</order>
<scope>
src/lib.rs
</scope>
<solutions>
<edit>
<path>
src/lib.rs
</path>
<find>
the text to replace
</find>
<put>
the new text
</put>
</edit>
<change>
a script that changes files
</change>
<check>
<run>
a script
</run>
</check>
</solutions>

WorkPlan is:"""


def write(name, args):
    def tag(n, t):
        return f"<{n}>\n{t}\n</{n}>\n"

    def step(s):
        rest = [(k, x) for k, v in s.items() if k != "kind" for x in (v if isinstance(v, list) else [v])]
        return tag(s["kind"], rest[0][1] if s["kind"] in ("read", "change") else "".join(tag(*r) for r in rest)[:-1])

    rows = []
    for k, v in args.items():
        for x in v if isinstance(v, list) else [v]:
            rows.append((k, "".join(map(step, x["steps"]))[:-1] if k == "solutions" else str(x)))
    return tag(name, "".join(tag(*r) for r in rows)[:-1])[:-1]


class Broken(Exception):
    pass


def tags(text, opened):
    """The tagged texts that make up all of `text`; anything else beside them is Broken."""
    out, at = [], 0
    while at < len(text):
        m = re.compile(opened).match(text, at)
        if not m:
            raise Broken(f"no tag at {text[at:at + 40]!r}")
        end = f"</{m[1]}>"
        close = text.find(f"\n{end}\n", m.end() - 1)
        if close < 0:
            raise Broken(f"{m[0].strip()} does not end")
        out.append((m[1], text[m.end():close]))
        at = close + len(end) + 2
    return out


def read(reply):
    """(tool, arguments) of the one call that ends a reply."""
    m = re.search(r"(?:\A|\n)<(work|file_read|finish)>\n(.*\n)</\1>\s*\Z", reply, re.S)
    if not m:
        raise Broken("no call in the form at the end")
    args = {}
    lists = {"scope": [], "solutions": []} if m[1] == "work" else {}
    for k, t in tags(m[2], r"<(\w+)>\n"):
        if k == "solutions":
            steps = []
            for kind, body in tags(t + "\n", r"<(read|edit|change|check)>\n"):
                if kind in ("read", "change"):
                    steps.append({"kind": kind, "run": body})
                    continue
                s = {"kind": kind, **({"expect": []} if kind == "check" else {})}
                for n, x in tags(body + "\n", r"<(run|expect|path|find|put)>\n"):
                    if n == "expect" and kind == "check":
                        s["expect"].append(x)
                    elif n in s:
                        raise Broken(f"{n} twice")
                    else:
                        s[n] = x
                steps.append(s)
            lists[k].append({"steps": steps})
        elif k in lists:
            lists[k].append(t)
        elif k in args:
            raise Broken(f"{k} twice")
        else:
            args[k] = t
    return m[1], {**args, **lists}


def inside(name, call):
    """What stands inside a call's own tag."""
    return call[len(f"<{name}>\n"):-len(f"\n</{name}>")]


def in_text(ask):
    """The recorded request with a plan as one text of the model's own call."""
    ask = json.loads(json.dumps(ask))
    for t in ask["tools"]:
        if t["function"]["name"] == "work":
            plan = {"type": "string", "maxLength": 65536, "description": "the plan, in the form the system message gives"}
            t["function"]["parameters"] = {"type": "object", "properties": {"plan": plan}, "required": ["plan"], "additionalProperties": False}
    for m in ask["messages"]:
        for c in m.get("tool_calls") or []:
            if c["function"]["name"] == "work":
                plan = inside("work", write("work", json.loads(c["function"]["arguments"])))
                c["function"]["arguments"] = json.dumps({"plan": plan})
    old = "A call of the tool `work` is a WorkPlan:"
    assert ask["messages"][0]["content"].count(old) == 1
    ask["messages"][0]["content"] = ask["messages"][0]["content"].replace(old, PLAN)
    return ask


def in_form(ask):
    """The recorded request with nothing of it in JSON."""
    ask = {k: v for k, v in ask.items() if k != "tools"}
    out = []
    for m in ask["messages"]:
        if m["role"] == "assistant":
            calls = [write(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in m.get("tool_calls") or []]
            text = "\n\n".join([x for x in [m.get("content")] if x] + calls)
            m = {k: v for k, v in m.items() if k != "tool_calls"} | {"content": text}
        elif m["role"] == "tool":
            m = {"role": "user", "content": f"<tool_result>\n{m['content']}\n</tool_result>"}
        out.append(dict(m))
    old = "Use the tools by making tool calls."
    assert out[0]["content"].count(old) == 1
    out[0]["content"] = out[0]["content"].replace(old + " ", "") .replace("A call of the tool `work` is a WorkPlan:", FORM + "\nWorkPlan is:", 1)
    ask["messages"] = out
    return ask


def send(job):
    n, arm, turn = job
    with open(f"{exchanges}/{n:06}.forwarded.json") as f:
        ask = json.load(f)
    if arm in ("form", "grammar", "kinds"):
        ask = in_form(ask)
    if arm == "text":
        ask = in_text(ask)
    if len(arms) == 2:
        ask["max_tokens"] = 16384
    if arm in ("grammar", "kinds"):
        ask["structured_outputs"] = {"grammar": GRAMMAR if arm == "grammar" else KINDS}
    for wait in (5, 15, 30, None):
        try:
            r = urllib.request.Request(URL, json.dumps(ask).encode(), {"Content-Type": "application/json", "Authorization": "Bearer none"})
            with urllib.request.urlopen(r, timeout=280) as f:
                reply = json.load(f)
            break
        except (urllib.error.URLError, TimeoutError) as e:
            if wait is None:
                told = e.read()[:200] if isinstance(e, urllib.error.HTTPError) else ""
                return job, "no reply", f"{e} {told}", 0, None
            time.sleep(wait)
    got, used = reply["choices"][0], reply["usage"]["completion_tokens"]
    if arm in ("json", "text"):
        calls = [(c["function"]["name"], c["function"]["arguments"]) for c in got["message"].get("tool_calls") or []]
    else:
        text = got["message"].get("content") or ""
        try:
            name, args = read(text)
            calls = [(name, json.dumps(args))]
        except Broken as e:
            if got["finish_reason"] != "length" and "<" in text:
                return job, "broken", str(e), used, reply
            calls = []
    work = [a for name, a in calls if name == "work"]
    if not work:
        what = "other call" if calls else "cut" if got["finish_reason"] == "length" else "no call"
        return job, what, " ".join(name for name, _ in calls), used, reply
    broken = arm == "json" and isinstance(json.loads(work[0]).get("solutions"), str)
    if arm == "text":
        try:
            plan = json.loads(work[0]).get("plan")
            work[0] = json.dumps(read(f"<work>\n{plan.strip(chr(10))}\n</work>")[1])
        except (Broken, AttributeError) as e:
            return job, "broken", str(e), used, reply
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl") as f:
        f.write(work[0].replace("\n", " ") + "\n")
        f.flush()
        told = subprocess.run([om_loop, "call", "check", f.name], capture_output=True, text=True).stdout.strip()
    return job, "typed" if told.startswith("typed") else "broken" if broken else "untyped", told[:150], used, reply


def self_test():
    plan = {"order": "parallel", "scope": ["a.rs"], "solutions": [{"steps": [
        {"kind": "read", "run": "grep -n 'a\\|b' \"x\"\n\ncat <<E\n<b>\nE"},
        {"kind": "edit", "path": "a.rs", "find": "", "put": "line\n"},
        {"kind": "change", "run": "x"},
        {"kind": "check", "run": "y", "expect": ["1", "2"]},
        {"kind": "check", "run": "y", "expect": []}]}, {"steps": [{"kind": "read", "run": "z"}]}]}
    assert read("I look.\n" + write("work", plan)) == ("work", plan), read(write("work", plan))
    assert read(f"<work>\n{inside('work', write('work', plan))}\n</work>") == ("work", plan)
    assert read(write("file_read", {"path": "a", "first": 3})) == ("file_read", {"path": "a", "first": "3"})
    for bad in ("", "<work>\n<order>\nx</order>\n</work>",
                write("work", plan).replace("</read>", "</reed>", 1)):
        try:
            read(bad)
        except Broken:
            continue
        raise AssertionError(bad)


self_test()
if sys.argv[1:] != ["--self-test"]:
    exchanges, om_loop, out = sys.argv[1:4]
    arms = sys.argv[4:] or ["json", "form", "grammar"]
    if arms == ["json", "text"]:
        REQUESTS = range(30, 80)
    jobs = [(n, a, t) for n in REQUESTS for a in arms for t in ((1,) if len(arms) == 2 else (1, 2))]
    with cf.ThreadPoolExecutor(8) as pool:
        done = list(pool.map(send, jobs))
    with open(out + ".raw.jsonl", "w") as f:
        for job, what, more, _, reply in done:
            print(json.dumps([job, what, more, reply]), file=f)
    with open(out, "w") as f:
        for n in REQUESTS:
            with open(f"{exchanges}/{n:06}.forwarded.json", "rb") as r:
                print("request", n, "sha256", hashlib.sha256(r.read()).hexdigest(), file=f)
        for (n, a, t), what, more, used, _ in done:
            print(n, a, t, what, used, "|", more, file=f)
        for a in arms:
            seen = [w for (_, a2, _), w, _, _, _ in done if a2 == a]
            print("total", a, {w: seen.count(w) for w in sorted(set(seen))}, file=f)
