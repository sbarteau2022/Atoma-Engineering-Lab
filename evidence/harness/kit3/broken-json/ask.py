#!/usr/bin/env python3
"""Sends recorded requests again, as they were and with one text changed (PREREG.txt).

usage: ask.py EXCHANGES OM_LOOP OUT    EXCHANGES is the run folder of `om-server relay`

Provenance: written in this repository (2026-12-24). No source file is carried.
"""
import concurrent.futures as cf, hashlib, json, os, subprocess, sys, tempfile, urllib.request, urllib.error, time

URL = "https://integrate.api.nvidia.com/v1/chat/completions"
AFTER, BEFORE = [36, 48, 58, 62, 63, 72], [35, 47, 57, 61, 62, 63, 71]
OLD = "must be a list of solutions, and a string was sent"
SAYS = "Inside a string, JSON writes a backslash as \\\\ and a double quote as \\\""
RULE = f"\nThe arguments are JSON. {SAYS}; a call whose JSON breaks there does not run."
exchanges, om_loop, out = sys.argv[1:4]


def breaks(s):
    """Where a text stops being JSON, or none."""
    opened, i = [], 0
    while i < len(s):
        c = s[i]
        if c in "[{":
            opened.append("]" if c == "[" else "}")
        elif c in "]}":
            if not opened or opened.pop() != c:
                return i
        elif c == '"':
            i += 1
            while i < len(s) and s[i] != '"':
                if s[i] == "\\":
                    if s[i + 1 : i + 2] not in list('"\\/bfnrtu'):
                        return i
                    i += 1
                i += 1
            rest = s[i + 1 :].lstrip(" \n\t\r")
            if i >= len(s) or (rest and rest[0] not in ",:]}"):
                return min(i + 1, len(s))
        elif not opened and c not in " \n\t\r":
            return i
        i += 1
    return len(s) if opened else None


def refusal(sent):
    at = breaks(sent)
    if at is None:
        return OLD + ": send the list itself, not a text of it"
    place = f"at `{sent[at:at + 12]}`" if at < len(sent) else "at its end"
    return f"{OLD}: a text that stops being JSON after `{sent[max(0, at - 24):at]}`, {place}. {SAYS}"


def load(n, what):
    with open(f"{exchanges}/{n:06}.{what}") as f:
        return json.load(f)


def solutions(reply):
    for call in reply["choices"][0]["message"].get("tool_calls") or []:
        if call["function"]["name"] == "work":
            return call["function"]["arguments"], json.loads(call["function"]["arguments"]).get("solutions")
    return None, None


def changed(kind, n):
    ask = load(n, "forwarded.json")
    if kind == "R":
        _, sent = solutions(load(n - 1, "response.body"))
        last = ask["messages"][-1]
        assert last["content"].count(OLD) == 1 and isinstance(sent, str), n
        last["content"] = last["content"].replace(OLD, refusal(sent))
    else:
        assert ask["messages"][0]["role"] == "system"
        ask["messages"][0]["content"] += RULE
    return ask


def send(job):
    kind, n, arm, turn = job
    ask = load(n, "forwarded.json") if arm == "as-was" else changed(kind, n)
    body = json.dumps(ask).encode()
    for wait in (5, 15, 30, None):
        try:
            r = urllib.request.Request(URL, body, {"Content-Type": "application/json", "Authorization": "Bearer none"})
            with urllib.request.urlopen(r, timeout=280) as f:
                reply = json.load(f)
            break
        except (urllib.error.URLError, TimeoutError) as e:
            if wait is None:
                return job, f"no reply: {e}", ""
            time.sleep(wait)
    args, sent = solutions(reply)
    if args is None:
        names = [c["function"]["name"] for c in reply["choices"][0]["message"].get("tool_calls") or []]
        return job, "other call" if names else "cut" if reply["choices"][0]["finish_reason"] == "length" else "no call", " ".join(names)
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl") as f:
        f.write(args.replace("\n", " ") + "\n")
        f.flush()
        told = subprocess.run([om_loop, "call", "check", f.name], capture_output=True, text=True).stdout.strip()
    kind = "typed" if told.startswith("typed") else "broken" if isinstance(sent, str) else "untyped"
    return job, kind, told[:150]


jobs = [(k, n, a, t) for k, ns in (("R", AFTER), ("S", BEFORE)) for n in ns for a in ("as-was", "changed") for t in (1, 2)]
with cf.ThreadPoolExecutor(8) as pool:
    done = list(pool.map(send, jobs))
with open(out, "w") as f:
    for n in sorted(set(AFTER + BEFORE)):
        with open(f"{exchanges}/{n:06}.forwarded.json", "rb") as r:
            print("request", n, "sha256", hashlib.sha256(r.read()).hexdigest(), file=f)
    for (k, n, a, t), what, more in done:
        print(k, n, a, t, what, "|", more, file=f)
    for k in "RS":
        for a in ("as-was", "changed"):
            seen = [w for (k2, _, a2, _), w, _ in done if (k2, a2) == (k, a)]
            print("total", k, a, {w: seen.count(w) for w in sorted(set(seen))}, file=f)
