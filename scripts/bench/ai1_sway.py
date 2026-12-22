# Provenance: written in this repository, 2026-12-22, on the owner's word of that day. Consumer: the PR-AI-1 sitting.
"""How far throughput moves as AtomaIntelligence is tuned: every setting in every round, no margin and no verdict.

    python3 -I -B scripts/bench/ai1_sway.py --server BIN --model DIR --tokenizer-dir DIR --out DIR --source FILE
        --sizes BYTES[,..] --concurrency N[,..] --fit N --rounds N [--new-tokens N]

Settings: `default` (what om-server resolves), `w2`, `w4`, `w8` .. up to --fit (--max-running stated; the server
batches at least 2), and `learned` (the widest of those with --sched-policy fcfs-lane+width and one --width-costs file
kept over the rounds, so its later rounds start from what its earlier ones measured). The setting that goes first
moves each round.
EXPLORATORY: its text may not be the scoring text of a PR-AI-1 sitting, and no claim rests on it.
"""
import argparse
import hashlib
import json
import os
import pathlib
import platform
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I leaves the script's folder off the path
import inf1_read  # noqa: E402
from ai1_read import by_run, lines  # noqa: E402
from ai1_run import Runner, git  # noqa: E402


def settings(fit, costs):
    widths = [2**i for i in range(1, fit.bit_length()) if 2**i <= fit]
    if not widths:
        raise SystemExit("refused: --fit is under 2, the server's least width")
    return {"default": {}, **{"w%d" % w: {"width": w} for w in widths},
            "learned": {"width": widths[-1], "width_costs": costs}}


def read(env, runs, raw):
    """Each cell's median figures by setting, against `default` in the same rounds, and the spread of the medians."""
    inf1_read.NEW = env["new_tokens"]
    rows = by_run(raw)
    out = ["PR-AI-1 sway, EXPLORATORY, no verdict: commit %s" % env["commit"], "machine: %s" % env["machine"],
           "%d rounds, %d new tokens a request" % (env["rounds"], env["new_tokens"])]
    got = {}
    for run in runs:
        if not run["started"] or run["exit"] != 0 or run["oom"] or run["client_failures"]:
            out.append("LEFT OUT %s: started %s, exit %s, out of memory %s, client %s" % (
                run["run"], run["started"], run["exit"], run["oom"], run["client_failures"]))
            continue
        for cell in map(tuple, run["cells"]):
            asked = rows.get((run["run"], cell), [])
            broken = [inf1_read.breach(d) for d in asked if inf1_read.breach(d)]
            if broken or len(asked) != cell[1]:
                out.append("LEFT OUT %s cell %s: %d requests, %s" % (run["run"], cell, len(asked), broken))
                continue
            got.setdefault(cell, {}).setdefault(run["arm"], {})[run["round"]] = inf1_read.figures(asked)[0]
    for cell, arms in sorted(got.items()):
        out.append("cell %d prompt bytes, %d at once" % cell)
        middle = {}
        for arm, rounds in arms.items():
            ttft, decode, total = (statistics.median(f[i] for f in rounds.values()) for i in range(3))
            middle[arm] = total
            line = "  %-8s aggregate %.3f tok/s, decode %.3f tok/s a stream, TTFT %.0f ms" % (arm, total, decode, ttft)
            shared = [100 * (rounds[r][2] / arms["default"][r][2] - 1) for r in sorted(rounds)
                      if r in arms.get("default", {})]
            if arm != "default" and shared:
                line += "; against default by round: " + " ".join("%+.1f%%" % x for x in shared)
            out.append(line)
        best, worst = max(middle, key=middle.get), min(middle, key=middle.get)
        out.append("  sway: %s is %.1f%% over %s" % (best, 100 * (middle[best] / middle[worst] - 1), worst))
        if "default" in arms:
            base = [f[2] for f in arms["default"].values()]
            out.append("  default's own rounds differ by %.1f%%; a smaller sway than that shows nothing"
                       % (100 * (max(base) / min(base) - 1)))
    return "\n".join(out) + "\n"


def main(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("server", "model", "tokenizer-dir", "out", "source"):
        p.add_argument("--" + name, required=True)
    for name in ("sizes", "concurrency"):
        p.add_argument("--" + name, required=True, type=lambda s: [int(x) for x in s.split(",")])
    for name in ("fit", "rounds"):
        p.add_argument("--" + name, required=True, type=int)
    p.add_argument("--new-tokens", type=int, default=inf1_read.NEW)
    a = p.parse_args(argv)
    a.engine, a.tuning = "mlx", a.source
    if git("status", "--porcelain"):
        raise SystemExit("refused: the tree has changes, so no commit names this run")
    runner = Runner(a)
    env = {"commit": git("rev-parse", "HEAD"), "machine": "%s, %d cores" % (platform.platform(), os.cpu_count()),
           "rounds": a.rounds, "new_tokens": a.new_tokens, "argv": argv,
           "server_sha256": hashlib.sha256(pathlib.Path(a.server).read_bytes()).hexdigest(),
           "source_sha256": hashlib.sha256(pathlib.Path(a.source).read_bytes()).hexdigest()}
    (runner.out / "env.json").write_text(json.dumps(env, indent=1) + "\n")
    cells = [(size, n) for size in a.sizes for n in a.concurrency]
    arms = list(settings(a.fit, str(runner.out / "widths.bin")).items())
    for r in range(a.rounds):
        for arm, setting in arms[r % len(arms):] + arms[:r % len(arms)]:
            runner.run("r%d-%s" % (r, arm), "tune", arm, None, r, setting, cells)
    summary = read(env, lines(str(runner.out / "runs.jsonl")), lines(str(runner.out / "raw.jsonl")))
    (runner.out / "summary.txt").write_text(summary)
    print(summary, end="")


if __name__ == "__main__":
    main(sys.argv[1:])
