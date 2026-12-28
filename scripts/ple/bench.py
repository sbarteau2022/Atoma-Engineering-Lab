#!/usr/bin/env python3
"""Many dev tasks, one after the other or a few at once, hashed first and scored after (BENCH-1).

    MODEL_API_KEY=... python3 scripts/ple/bench.py run --tasks ../tasks.txt --out ../runs/bench \\
        --at-once 2 -- --kit ../ple --cache ../dataset --model NAME --base-url URL --arms rust-solo --minutes 120

    python3 scripts/ple/bench.py score --out ../runs/bench --cache ../dataset-with-graders

`run` gives every task of the list to scripts/ple/baseline.py without its
grader, each in a folder of its own under --out, and then writes
`handed-in.json`: for every task and harness whether a file was handed in, and
that file's SHA-256. What follows `--` is passed to baseline.py as it stands.
A task that has a result already is not run again, so a run that was cut
short is taken up by the same command.

`score` reads `handed-in.json`, fetches the graders into ANOTHER folder
(--cache; never the one the runs read), and scores each file that is still the
one whose hash was written down. A task with no file scores 0, as in the
competition. A file its grader gave no score for is counted apart and left out
of the mean, and that is said.

A paid model has a limit here: with `--usd-per-million FRESH,CACHED,OUT` and
`--stop-at DOLLARS` before the `--`, no task is started once the finished runs
under --out have cost that much at those prices. FRESH is the price of input
read new; where the endpoint also charges for writing its cache, as Claude's
does, state that higher price, so the sum errs high. The limit is looked at
when a task is about to start: the tasks then running are not in the sum, so
with `--at-once N` up to N tasks' cost can come on top.

The list of tasks is a file outside git, one name a line: the dataset's names
do not belong in this repository. Keep --out and both caches outside git too.

What the mean is not: the leaderboard's number. It is over the tasks of the
list, each run once unless baseline.py is told otherwise, with the time limit
given here and not the competition's six hours.

Provenance: written in this repository (packet BENCH-1, 2026-12-28).
"""

import argparse
import concurrent.futures
import hashlib
import json
import pathlib
import re
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
KEPT = ("seconds", "model_calls", "requests", "input_tokens", "cache_read_tokens", "output_tokens", "ended")


def names(text):
    """The tasks of a list: one a line, `#` begins a note, each once."""
    out = []
    for line in text.splitlines():
        name = line.partition("#")[0].strip()
        if not name or name in out:
            continue
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name):
            sys.exit(f"{name!r} is not a task's name")
        out.append(name)
    return out


def prices(said):
    """Dollars a million tokens: input read new, input read from the cache, output."""
    try:
        fresh, cached, written = (float(x) for x in said.split(","))
    except ValueError:
        sys.exit(f"{said!r} is not three prices, as in 2.5,0.1,10")
    if min(fresh, cached, written) < 0:
        sys.exit(f"{said!r} holds a price below nothing")
    return fresh, cached, written


def spent(out, tasks, per_million):
    """What the finished runs of `tasks` cost at these prices, in dollars."""
    fresh, cached, written = per_million
    total = 0.0
    for task in tasks:
        result = out / task / "results.json"
        if not result.is_file():
            continue
        for r in json.loads(result.read_text())["arms"].values():
            read, kept_read = r.get("input_tokens") or 0, r.get("cache_read_tokens") or 0
            total += (read - kept_read) * fresh + kept_read * cached + (r.get("output_tokens") or 0) * written
    return total / 1e6


def over(out, tasks, per_million, limit):
    """Why no further task starts, or None while the limit is not reached."""
    if limit is None:
        return None
    so_far = spent(out, tasks, per_million)
    if so_far < limit:
        return None
    return f"not started: about ${so_far:.2f} is spent and the limit is ${limit:.2f}"


def handed_in(out, tasks, held=None):
    """One row for every harness of every task, in the order of their names;
    a task whose run left no result has one row that says so, or says why it
    was held back."""
    rows = []
    for task in sorted(tasks):
        result = out / task / "results.json"
        if not result.is_file():
            rows.append({"task": task, "arm": None, "delivered": False, "sha256": None, "artifact": None,
                         "ended": (held or {}).get(task, "the run left no result")})
            continue
        for arm, r in sorted(json.loads(result.read_text())["arms"].items()):
            rows.append({"task": task, "arm": arm, "delivered": bool(r.get("delivered")),
                         "sha256": r.get("sha256"), "artifact": r.get("artifact"),
                         **{k: r.get(k) for k in KEPT}})
    return rows


def kept(out, row):
    """The file of a row, if it is still the one whose hash was written down."""
    file = out / row["task"] / row["arm"] / "submission" / "file"
    if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != row["sha256"]:
        sys.exit(f"{file} is not the file that was handed in (its SHA-256 was {row['sha256']})")
    return file


def mean(rows):
    """The mean score, over how many, and how many files had no score. No file
    is a score of 0; a file without a score is left out."""
    scores = [0.0 if not r["delivered"] else r["score"] for r in rows]
    counted = [s for s in scores if s is not None]
    return (sum(counted) / len(counted) if counted else None), len(counted), len(scores) - len(counted)


def show(rows, columns):
    print(*columns, sep=" | ")
    for r in rows:
        print(*(r.get(c) for c in columns), sep=" | ", flush=True)


def run(a, rest):
    tasks = names(a.tasks.read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    held = {}

    def one(task):
        if (a.out / task / "results.json").is_file():
            return task, "kept from before"
        if (a.out / task).exists():
            return task, f"{a.out / task} is there without a result: move it away to run the task again"
        if why := over(a.out, tasks, a.usd_per_million, a.stop_at):
            held[task] = why
            return task, why
        with open(a.out / f"{task}.log", "wb") as log:
            done = subprocess.run([sys.executable, HERE / "baseline.py", "--task", task, "--out", a.out / task,
                                   "--no-grader", *rest], stdout=log, stderr=log, check=False)
        return task, "ran" if done.returncode == 0 else f"baseline.py ended with {done.returncode}; see {log.name}"

    with concurrent.futures.ThreadPoolExecutor(a.at_once) as pool:
        for task, said in pool.map(one, tasks):
            print(f"{task}: {said}", flush=True)
    rows = handed_in(a.out, tasks, held)
    (a.out / "handed-in.json").write_text(json.dumps(rows, indent=1))
    show(rows, ("task", "arm", "delivered", "sha256", *KEPT))
    if a.usd_per_million:
        print(f"about ${spent(a.out, tasks, a.usd_per_million):.2f} spent at the prices given, "
              f"{len(held)} tasks held back by the limit")
    print(f"{sum(r['delivered'] for r in rows)} of {len(rows)} handed a file in; hashes are in "
          f"{a.out / 'handed-in.json'}. Score them with `bench.py score` and a cache that holds the graders.")


def score(a):
    listed = a.out / "handed-in.json"
    if not listed.is_file():
        sys.exit(f"{listed} is not there: `bench.py run` writes it before any grader is fetched")
    rows = json.loads(listed.read_text())
    for r in rows:
        r["score"] = None
        if not r["delivered"]:
            continue
        file, to = kept(a.out, r), a.out / r["task"] / f"score-{r['arm']}"
        if to.exists():
            sys.exit(f"{to} is there already: move it away to score the file again")
        done = subprocess.run(
            [sys.executable, HERE / "baseline.py", "--task", r["task"], "--cache", a.cache, "--out", to,
             "--score", file, "--at", r["artifact"], *(["--plain-image"] if a.plain_image else [])],
            capture_output=True, text=True, check=False)
        found = re.findall(r"(?m)^score (\S+)$", done.stdout)
        if done.returncode == 0 and found:
            r["score"] = float(found[-1])
        else:
            print(f"{r['task']} {r['arm']}: no score: {(done.stdout + done.stderr)[-400:]}", flush=True)
    (a.out / "scores.json").write_text(json.dumps(rows, indent=1))
    show(rows, ("task", "arm", "delivered", "score", "seconds", "input_tokens", "cache_read_tokens",
                "output_tokens", "ended"))
    for arm in sorted({r["arm"] for r in rows if r["arm"]}):
        value, n, left_out = mean([r for r in rows if r["arm"] == arm])
        print(f"{arm}: mean {'n/a' if value is None else format(value, '.4f')} over {n} tasks "
              f"(no file counts 0); {left_out} left out because the grader gave no score")
    unrun = [r["task"] for r in rows if r["arm"] is None]
    if unrun:
        print(f"not run, and in no mean: {', '.join(unrun)}")


def main():
    argv, rest = sys.argv[1:], []
    if "--" in argv:
        at = argv.index("--")
        argv, rest = argv[:at], argv[at + 1:]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="what", required=True)
    r = sub.add_parser("run", help="run every task of a list without its grader, then write the hashes down")
    r.add_argument("--tasks", type=pathlib.Path, required=True, help="a file outside git, one task's name a line")
    r.add_argument("--out", type=pathlib.Path, required=True, help="a folder outside git")
    r.add_argument("--at-once", type=int, default=1, help="how many tasks share the model and this machine")
    r.add_argument("--usd-per-million", type=prices, metavar="FRESH,CACHED,OUT",
                   help="dollars a million tokens: input read new, input from the cache, output")
    r.add_argument("--stop-at", type=float, metavar="DOLLARS",
                   help="start no task once the finished runs have cost this much (needs --usd-per-million)")
    s = sub.add_parser("score", help="score the files whose hashes `run` wrote down")
    s.add_argument("--out", type=pathlib.Path, required=True)
    s.add_argument("--cache", type=pathlib.Path, required=True, help="where the tasks are kept WITH their graders")
    s.add_argument("--plain-image", action="store_true")
    a = ap.parse_args(argv)
    a.out = a.out.resolve()
    if a.what == "run":
        if a.stop_at is not None and not a.usd_per_million:
            ap.error("--stop-at needs --usd-per-million")
        if any(x in rest for x in ("--task", "--out", "--score", "--no-grader")):
            ap.error("--task, --out, --score and --no-grader are set by this script")
        return run(a, rest)
    if rest:
        ap.error("`score` passes nothing on")
    return score(a)


if __name__ == "__main__":
    main()
