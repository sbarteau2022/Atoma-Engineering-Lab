# Provenance: written in this repository, packet INT-6, 2026-12-22. Consumer: scripts/bench/ai1_read.py.
"""Drives om-server through arms A1, G, R and D of PR-AI-1 over the axes it has flags for.

    python3 -I -B scripts/bench/ai1_run.py check|sitting --server BIN --engine reference|mlx --model DIR
        --tokenizer-dir DIR --out DIR --tuning FILE --scoring FILE --sizes BYTES[,..] --concurrency N[,..]
        --fit N --memory-budget BYTES --rounds N

check    proves the runner against the reference executor, which loads no weights. No time in it means anything.
sitting  the test: the MLX executor, a committed tree, the owner's margin in PR-AI-1, the grid's concurrencies.
--fit is the largest max_running the machine's memory holds, and edge threads run from 1 to its core count. Tuning
reads --tuning and scoring reads --scoring; the two may not share text. Every server run is one row of runs.jsonl,
whether it started or not, and every request one row of raw.jsonl.
"""
import argparse
import hashlib
import json
import os
import pathlib
import platform
import random
import re
import signal
import socket
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # -I leaves the script's folder off the path
import ai1_read  # noqa: E402
from inf1_client import NEW_TOKENS, prompt  # noqa: E402

SEEDS = (1, 2, 3, 4, 5)
GRID = (1, 2, 4, 8, 16)  # PR-INF-1's concurrencies
# D: the fixed values of the source's drivers that a flag can set: max_running 4 (evidence/intake/scheduler/AUDIT.txt,
# examples/rt_generate.rs:92-102). The source has no server edge, so it states no edge thread count.
D = {"width": 4}
WIDTH_FLAG = {"reference": "--ref-max-running", "mlx": "--max-running"}
OOM = re.compile(r"out of memory|outofmemory|insufficient memory|failed to allocate|cannot allocate memory", re.I)
SHARED = 64  # tuning and scoring text may not share a run of twice this many bytes
START_S, STOP_S = 600, 120


def space(fit, cores):
    return [{"width": w, "edge_threads": t} for w in range(1, fit + 1) for t in range(1, cores + 1)]


def draws(grid, seed):
    """As many uniform draws from the grid's values as the grid has cells."""
    rng = random.Random(seed)
    return [grid[rng.randrange(len(grid))] for _ in grid]


def flags(engine, setting):
    """The server's own flags for a setting; a value the setting does not name is left to the server."""
    out = [WIDTH_FLAG[engine], str(setting["width"])] if "width" in setting else []
    if "width_costs" in setting:
        out += ["--sched-policy", "fcfs-lane+width", "--width-costs", setting["width_costs"]]
    return out + (["--edge-threads", str(setting["edge_threads"])] if "edge_threads" in setting else [])


def disjoint(tuning, scoring):
    """Refuses workloads that share text: every shared run of 2 * SHARED bytes holds one of these pieces."""
    pieces = {tuning[i:i + SHARED] for i in range(0, len(tuning) - SHARED + 1, SHARED)}
    for i in range(len(scoring) - SHARED + 1):
        if scoring[i:i + SHARED] in pieces:
            raise SystemExit("refused: the tuning and scoring workloads share text (scoring byte %d)" % i)


def swap_bytes():
    """Swap in use, or None where this machine does not say."""
    if sys.platform == "darwin":
        r = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True)
        used = re.search(r"used = ([0-9.]+)M", r.stdout)
        return int(float(used[1]) * 2**20) if used else None
    kb = dict(re.findall(r"^(Swap\w+):\s+(\d+) kB", pathlib.Path("/proc/meminfo").read_text(), re.M))
    return (int(kb["SwapTotal"]) - int(kb["SwapFree"])) * 1024 if len(kb) >= 2 else None


def peak_bytes(pid):
    """The server's peak memory so far and what measured it."""
    if sys.platform == "darwin":
        r = subprocess.run(["footprint", str(pid)], capture_output=True, text=True)
        found = re.search(r"phys_footprint_peak:\s+([0-9.]+) (KB|MB|GB)", r.stdout)
        unit = {"KB": 2**10, "MB": 2**20, "GB": 2**30}
        return (int(float(found[1]) * unit[found[2]]) if found else None), "macOS footprint phys_footprint_peak"
    try:
        found = re.search(r"^VmHWM:\s+(\d+) kB", pathlib.Path("/proc/%d/status" % pid).read_text(), re.M)
    except OSError:
        found = None
    return (int(found[1]) * 1024 if found else None), "linux VmHWM, resident set and not device memory"


class Runner:
    def __init__(self, a):
        self.a, self.out, self.runs, self.raw = a, pathlib.Path(a.out).resolve(), [], []
        (self.out / "servers").mkdir(parents=True)
        (self.out / "record").mkdir()

    def ask(self, port, source, size, streams, label, into):
        """One cell through inf1_client's requests; returns why the client itself failed, if it did."""
        r = subprocess.run([sys.executable, "-I", "-B", str(HERE / "ai1_client.py"), self.a.engine, str(port),
                            pathlib.Path(self.a.tokenizer_dir).name, source, str(size), str(streams), label, str(self.a.new_tokens)],
                           capture_output=True, text=True)
        with open(self.out / into, "a") as f:
            f.write(r.stdout)
        if into == "raw.jsonl":
            self.raw += [json.loads(x) for x in r.stdout.splitlines()]
        return "client for %s exit %d: %s" % (label, r.returncode, r.stderr[-400:]) if r.returncode else None

    def run(self, name, phase, arm, seed, round_, setting, cells):
        """One server with one setting: warm-up, its cells, and what it left."""
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        a = self.a
        cmd = [a.server, "--listen", "127.0.0.1:%d" % port, "--engine", a.engine, "--model", a.model,
               "--tokenizer-dir", a.tokenizer_dir, "--run-dir", str(self.out / "record" / name)]
        cmd += flags(a.engine, setting)
        source = a.tuning if phase == "tune" else a.scoring
        log = self.out / "servers" / (name + ".log")
        row = {"run": name, "phase": phase, "arm": arm, "seed": seed, "round": round_, "setting": setting,
               "command": cmd, "cells": cells, "started": False, "listen_s": None, "peak_bytes": None,
               "peak_source": None, "client_failures": [], "swap_before": swap_bytes()}
        begun = time.monotonic()
        with open(log, "w") as f:
            server = subprocess.Popen(cmd, stdout=f, stderr=f)
        try:
            while server.poll() is None and time.monotonic() - begun < START_S:
                if "om-server: listening on " in log.read_text(errors="replace"):
                    row["started"], row["listen_s"] = True, time.monotonic() - begun
                    break
                time.sleep(0.05)
            if row["started"]:
                failed = [self.ask(port, source, cells[0][0], "warmup", "%s warmup" % name, "warmups.jsonl")]
                failed += [self.ask(port, source, size, n, "%s %d %d" % (name, size, n), "raw.jsonl")
                           for size, n in cells]
                row["client_failures"] = [x for x in failed if x]
                if server.poll() is None:
                    row["peak_bytes"], row["peak_source"] = peak_bytes(server.pid)
                    server.send_signal(signal.SIGTERM)
                    try:
                        server.wait(timeout=STOP_S)
                    except subprocess.TimeoutExpired:
                        pass  # killed below, and the row says who killed it
        finally:
            # A server that never listened or did not stop: the runner's own kill, not the machine's.
            row["killed_by_runner"] = server.poll() is None
            if row["killed_by_runner"]:
                server.kill()
            row["exit"] = server.wait()
        row["wall_s"], row["swap_after"] = time.monotonic() - begun, swap_bytes()
        text = log.read_text(errors="replace")
        errors = [d.get("error") or "" for d in self.raw if d["label"].startswith(name + " ")]
        killed_by_the_machine = row["exit"] == -signal.SIGKILL and not row["killed_by_runner"]
        row["oom"] = killed_by_the_machine or any(OOM.search(x) for x in [text, *errors])
        row["log_tail"] = text[-1500:]
        self.runs.append(row)
        with open(self.out / "runs.jsonl", "a") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")
        print("%s %s exit %s" % (name, setting, row["exit"]), file=sys.stderr)


def git(*args):
    return subprocess.run(["git", "-C", str(HERE), *args], check=True, capture_output=True, text=True).stdout.strip()


def arguments(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("check", "sitting"))
    for name in ("server", "model", "tokenizer-dir", "out", "tuning", "scoring"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--engine", required=True, choices=sorted(WIDTH_FLAG))
    for name in ("sizes", "concurrency"):
        p.add_argument("--" + name, required=True, type=lambda s: [int(x) for x in s.split(",")])
    for name in ("fit", "memory-budget", "rounds"):
        p.add_argument("--" + name, required=True, type=int)
    a = p.parse_args(argv)
    a.new_tokens = NEW_TOKENS
    if (a.mode == "check") != (a.engine == "reference"):
        raise SystemExit("refused: check runs --engine reference and sitting runs --engine mlx")
    if a.mode == "sitting":
        if ai1_read.margin(ai1_read.ONE_MIND.read_text()) is None:
            raise SystemExit("refused: PR-AI-1's margin is unset, and no timed number is read before it is")
        if git("status", "--porcelain"):
            raise SystemExit("refused: the tree has changes, so no commit names this run")
        if tuple(a.concurrency) != GRID or len(a.sizes) != 4 or a.rounds < ai1_read.MIN_ROUNDS:
            raise SystemExit("refused: a sitting is 4 context sizes, concurrency %s and %d rounds or more"
                             % (GRID, ai1_read.MIN_ROUNDS))
    return a


def main(argv):
    a = arguments(argv)
    cells = [(size, n) for size in a.sizes for n in a.concurrency]
    # The client warms up on the fourth run of the source, so at least four of them are read.
    used = max(a.sizes) * max(4, *a.concurrency)
    sources = {}
    for role, path in (("tuning", a.tuning), ("scoring", a.scoring)):
        sources[role] = pathlib.Path(path).read_bytes()[:used]
        for size in a.sizes:
            prompt(sources[role], size, max(4, *a.concurrency) - 1)
    disjoint(sources["tuning"], sources["scoring"])
    grid = space(a.fit, os.cpu_count())
    runner = Runner(a)
    env = {"mode": a.mode, "engine": a.engine, "commit": git("rev-parse", "HEAD"),
           "tree_changed": bool(git("status", "--porcelain")),
           "server_sha256": hashlib.sha256(pathlib.Path(a.server).read_bytes()).hexdigest(),
           "machine": "%s, %d cores" % (platform.platform(), os.cpu_count()), "fit": a.fit,
           "memory_budget_bytes": a.memory_budget, "rounds": a.rounds, "cells": cells, "argv": argv,
           "sources_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in sources.items()}}
    (runner.out / "env.json").write_text(json.dumps(env, indent=1) + "\n")
    (runner.out / "raw.jsonl").touch()
    for i, setting in enumerate(grid):
        runner.run("t-G-%d" % i, "tune", "G", None, 0, setting, cells)
    for seed in SEEDS:
        for i, setting in enumerate(draws(grid, seed)):
            runner.run("t-R%d-%d" % (seed, i), "tune", "R", seed, 0, setting, cells)
    rows = ai1_read.by_run(runner.raw)
    arms = [("A1", None, dict.fromkeys(cells, {})), ("D", None, dict.fromkeys(cells, D))]
    arms += [(arm, seed, ai1_read.choose(env, runner.runs, rows, arm, seed))
             for arm, seed in [("G", None)] + [("R", s) for s in SEEDS]]
    for r in range(a.rounds):
        # The arm that goes first moves each round, so the rounds are interleaved.
        for arm, seed, chosen in arms[r % len(arms):] + arms[:r % len(arms)]:
            groups = {}
            for cell, setting in chosen.items():
                groups.setdefault(json.dumps(setting, sort_keys=True), []).append(cell)
            for k, (setting, own) in enumerate(groups.items()):
                runner.run("s%d-%s-%d" % (r, ai1_read.name_of(arm, seed), k), "score", arm, seed, r,
                           json.loads(setting), own)
    summary = ai1_read.main(str(runner.out))
    (runner.out / "summary.txt").write_text(summary)
    print(summary, end="")


if __name__ == "__main__":
    main(sys.argv[1:])
