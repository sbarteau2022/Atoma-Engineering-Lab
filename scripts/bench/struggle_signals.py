#!/usr/bin/env python3
# Provenance: written in this repository for packet LESSON-1 (ONE_MIND.md section 8.4.44), 2026-12-24.
# Counts, over the recorded sessions of corpus c3, what an agent's own record shows about its struggles: the
# checks it ran (cargo check, test, clippy, fmt --check), which failed, whether the same check later passed, how
# often a failed check was followed by the same failure, and what part of the session came after the first failure.
# Read from the last request of each session, which carries the whole history; the reply to it is not in it.
# A check failed when its result is not exit 0 or its output holds a compiler, linter or test failure line (a check
# piped into another command loses its exit code, so the output is read too).
# Usage: python3 -I -B scripts/bench/struggle_signals.py <dir of extracted sessions>
import json
import os
import re
import sys

BAD = re.compile(r"^(error(\[E\d{4}\])?:|test result: FAILED|Diff in )", re.M)
CHECK = re.compile(r"cargo (check|test|clippy|fmt)\b([^|;&\n]*)")
NAME = re.compile(r"-D clippy::([a-z-]+)|#\[deny\(clippy::([a-z_]+)|error\[(E\d{4})\]")


def last_request(path):
    d = os.path.join(path, "record", "exchanges")
    name = max(f for f in os.listdir(d) if f.endswith(".request.json"))
    with open(os.path.join(d, name), encoding="utf-8") as f:
        return json.load(f)["messages"]


def checks(messages):
    """(index of the call among all calls, check names, failed, names of the diagnostics, script) per check call."""
    calls, order = {}, []
    for m in messages:
        for c in m.get("tool_calls") or []:
            calls[c["id"]] = (len(order), c["function"])
            order.append(c["id"])
    out = []
    for m in messages:
        if m["role"] != "tool":
            continue
        at, fn = calls[m["tool_call_id"]]
        if fn["name"] != "shell":
            continue
        try:
            script = json.loads(fn["arguments"]).get("script", "")
        except ValueError:
            continue
        ran = {k for k, rest in CHECK.findall(script) if k != "fmt" or "--check" in rest}
        if not ran:
            continue
        text = m["content"] if isinstance(m["content"], str) else json.dumps(m["content"])
        failed = not text.startswith("exit_code=0") or bool(BAD.search(text))
        names = {(a or b or c).replace("_", "-") for a, b, c in NAME.findall(text)}
        out.append((at, frozenset(ran), failed, frozenset(names), script))
    return out, len(order)


def main(argv):
    if len(argv) != 2:
        print("usage: struggle_signals.py <sessions dir>", file=sys.stderr)
        return 2
    rows = []
    for s in sorted(os.listdir(argv[1])):
        if not re.fullmatch(r"s\d+", s):
            continue
        path = os.path.join(argv[1], s)
        with open(os.path.join(path, "RUN.txt"), encoding="utf-8") as f:
            task = next(l.split()[1] for l in f if l.startswith("focus "))
        got, n = checks(last_request(path))
        bad = [c for c in got if c[2]]
        turned = sum(any(not l[2] and c[1] & l[1] for l in got if l[0] > c[0]) for c in bad)
        again = sum(any(p[3] & c[3] for p in bad if p[0] < c[0]) for c in bad)
        same = sum(any(p[4] == c[4] for p in bad if p[0] < c[0]) for c in bad)
        after = (n - 1 - bad[0][0]) if bad else 0
        rows.append((s, task, n, len(got), len(bad), turned, again, same, after))
    if not rows:
        print("struggle_signals: no session under %s" % argv[1], file=sys.stderr)
        return 2
    print("session task calls checks failed later_passed same_diagnostic_again same_command_failed_again calls_after_first_failure")
    for r in rows:
        print(*r)
    for task in sorted({r[1] for r in rows}) + ["all"]:
        of = [r for r in rows if task in (r[1], "all")]
        hit = [r for r in of if r[4]]
        calls = sum(r[2] for r in of)
        print("task=%s sessions=%d with_failed_check=%d with_two_or_more=%d failed_checks=%d later_passed=%d "
              "same_diagnostic_again=%d same_command_failed_again=%d calls=%d mean_calls_with=%.1f "
              "mean_calls_without=%.1f calls_after_first_failure=%d" % (
                  task, len(of), len(hit), sum(r[4] > 1 for r in of), sum(r[4] for r in of), sum(r[5] for r in of),
                  sum(r[6] for r in of), sum(r[7] for r in of), calls,
                  sum(r[2] for r in hit) / max(1, len(hit)),
                  (calls - sum(r[2] for r in hit)) / max(1, len(of) - len(hit)), sum(r[8] for r in of)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
