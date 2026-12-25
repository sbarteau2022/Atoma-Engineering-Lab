#!/usr/bin/env python3
# Provenance: written in this repository for packet LESSON-1 (ONE_MIND.md section 8.4.68), 2026-12-24.
# From an `om-loop arms results v1` file: how often another run of a task passes, given that one run of it failed
# (every ordered pair of two different runs of the same task whose first failed, all arms pooled), and the share of
# the tokens that went into runs that did not pass. The pairs are not independent and the arms' policies differ.
# Usage: python3 -I -B scripts/bench/retry_base.py <results file>
import re
import sys


def main(argv):
    if len(argv) != 2:
        print("usage: retry_base.py <om-loop arms results v1>", file=sys.stderr)
        return 2
    with open(argv[1], encoding="utf-8") as f:
        text = f.read()
    runs, tokens = {}, {"yes": 0, "no": 0}
    for task, passed, n in re.findall(r"^run \S+ (\S+) exit=\d+ passed=(yes|no) tokens=(\d+)", text, re.M):
        runs.setdefault(task, []).append(passed == "yes")
        tokens[passed] += int(n)
    if not runs:
        print("retry_base: no run line in %s" % argv[1], file=sys.stderr)
        return 2
    good = pairs = 0
    for task, got in runs.items():
        k, n = sum(got), len(got)
        good += k * (n - k)
        pairs += (n - k) * (n - 1)
        print("task=%s runs=%d passed=%d" % (task, n, k))
    total = sum(len(g) for g in runs.values())
    print("runs=%d passed=%d tokens=%d tokens_in_runs_that_did_not_pass=%d share=%.3f" % (
        total, sum(map(sum, runs.values())), sum(tokens.values()), tokens["no"], tokens["no"] / sum(tokens.values())))
    print("another_run_passes_given_one_failed=%d/%d=%.3f" % (good, pairs, good / pairs if pairs else 0.0))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
