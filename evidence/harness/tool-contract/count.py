#!/usr/bin/env python3
# Provenance: written in this repository (2026-12-24, ONE_MIND.md §8.4.43). No source is carried.
"""Counts of PREREG.txt. usage: count.py TOKENIZER_JSON TOOLS_JSON CALLS_JSON REPOSITORY

Needs the package `tokenizers`; nothing here runs a model."""
import json
import subprocess
import sys

from tokenizers import Tokenizer

END = "\n</parameter>\n"


def bounds(s):
    out = []
    if "minimum" in s or "maximum" in s:
        out.append(f"{s.get('minimum', '')} to {s.get('maximum', '')}")
    if "maxLength" in s:
        out.append(f"at most {s['maxLength']} bytes")
    if "minItems" in s or "maxItems" in s:
        out.append(f"{s.get('minItems', 0)} to {s.get('maxItems', '')} items")
    return ", ".join(out)


def note(s):
    return "; ".join(x for x in (s.get("description", "").rstrip("."), bounds(s)) if x)


def ts(s):
    """The TypeScript type of a schema, notes as doc comments."""
    if "enum" in s:
        return " | ".join(json.dumps(v) for v in s["enum"])
    t = s["type"]
    if t == "object":
        need = s.get("required", [])
        rows = []
        for k, v in s["properties"].items():
            c = f"/** {note(v)} */ " if note(v) else ""
            rows.append(f"{c}{k}{'' if k in need else '?'}: {ts(v)}")
        return "{ " + ", ".join(rows) + " }"
    if t == "array":
        c = f"/** {note(s['items'])} */ " if note(s["items"]) else ""
        return f"Array<{c}{ts(s['items'])}>"
    return {"string": "string", "integer": "number", "number": "number", "boolean": "boolean"}[t]


def as_types(tool):
    f = tool["function"]
    return f"/** {f['description']} */\ntype {f['name']} = {ts(f['parameters'])};"


def slots(path, s, need):
    """(path, what the slot holds) for each text a value of the schema has."""
    opt = "" if need else "optional; "
    if s.get("type") == "object" and "enum" not in s:
        for k, v in s["properties"].items():
            yield from slots(f"{path}.{k}" if path else k, v, k in s.get("required", []))
    elif s.get("type") == "array":
        yield from ((p, "; ".join(x for x in (note(s) if i == 0 else "", w) if x))
                    for i, (p, w) in enumerate(slots(path + "[0]", s["items"], True)))
    else:
        yield path, opt + ts(s) + (f": {note(s)}" if note(s) else "")


def as_call(tool):
    f = tool["function"]
    body = "".join(f"<parameter={p}>\n{w}\n</parameter>\n" for p, w in slots("", f["parameters"], True))
    return f"{f['description']}\n<function={f['name']}>\n{body}</function>"


def call_json(name, args):
    def text(v):
        return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    body = "".join(f"<parameter={k}>\n{text(v)}\n</parameter>\n" for k, v in args.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def leaves(path, v):
    if isinstance(v, dict):
        for k, x in v.items():
            yield from leaves(f"{path}.{k}" if path else k, x)
    elif isinstance(v, list):
        for i, x in enumerate(v):
            yield from leaves(f"{path}[{i}]", x)
    else:
        yield path, v if isinstance(v, str) else json.dumps(v)


def call_flat(name, args):
    body = "".join(f"<parameter={p}>\n{t}\n</parameter>\n" for p, t in leaves("", args))
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def tag(name, text):
    return f"<{name}>\n{text}\n</{name}>"


def step_tags(step):
    """An arm of a choice is its own tag; an arm with one member holds that text and nothing else."""
    rest = {k: v for k, v in step.items() if k != "kind"}
    if len(rest) == 1:
        return tag(step["kind"], next(iter(rest.values())))
    rows = [tag(k, x) for k, v in rest.items() for x in (v if isinstance(v, list) else [v])]
    return tag(step["kind"], "\n".join(rows))


def call_tags(name, args):
    """Added after the first count (RESULTS.txt 3): a list writes its member's tag once for each item."""
    rows = [("order", args["order"])] + [("scope", x) for x in args["scope"]]
    rows += [("solutions", "\n".join(step_tags(st) for st in s["steps"])) for s in args["solutions"]]
    body = "".join(f"<parameter={k}>\n{t}\n</parameter>\n" for k, t in rows)
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def main():
    tok = Tokenizer.from_file(sys.argv[1])
    tools = json.load(open(sys.argv[2], encoding="utf-8"))
    calls = json.load(open(sys.argv[3], encoding="utf-8"))

    def n(text):
        return len(tok.encode(text, add_special_tokens=False).ids)

    print("list (ids)          json  types   call")
    total = [0, 0, 0]
    for t in tools:
        row = [n("\n" + w) for w in (json.dumps(t, ensure_ascii=False), as_types(t), as_call(t))]
        total = [a + b for a, b in zip(total, row)]
        print(f"  {t['function']['name']:<16}" + "".join(f"{x:7d}" for x in row))
    print(f"  {'all':<16}" + "".join(f"{x:7d}" for x in total))
    print(f"  share of json    {1:7.3f}{total[1] / total[0]:7.3f}{total[2] / total[0]:7.3f}")

    print("calls of work (ids)  json   flat   tags  flat/json  tags/json  steps  bytes of scripts")
    a = b = d = 0
    ends = 0
    for c in calls:
        x, y, z = (n(f("work", c["args"])) for f in (call_json, call_flat, call_tags))
        a, b, d = a + x, b + y, d + z
        texts = [t for _, t in leaves("", c["args"])]
        ends += sum(END in f"\n{t}\n" for t in texts)
        steps = sum(len(s["steps"]) for s in c["args"]["solutions"])
        size = sum(len(st.get("run", "").encode()) for s in c["args"]["solutions"] for st in s["steps"])
        print(f"  {c['exchange']:<16}{x:7d}{y:7d}{z:7d}{y / x:11.3f}{z / x:11.3f}{steps:7d}{size:9d}")
    print(f"  {'all':<16}{a:7d}{b:7d}{d:7d}{b / a:11.3f}{d / a:11.3f}")
    print(f"texts of these calls that hold the ending line: {ends}")
    files = subprocess.run(["git", "-C", sys.argv[4], "ls-files", "-z"], capture_output=True, check=True).stdout
    names = [f for f in files.decode().split("\0") if f]
    hold = []
    for f in names:
        try:
            if END.encode() in open(f"{sys.argv[4]}/{f}", "rb").read():
                hold.append(f)
        except (FileNotFoundError, IsADirectoryError):
            pass
    print(f"tracked files that hold it: {len(hold)} of {len(names)}")
    for f in hold:
        print("  " + f)


main()
