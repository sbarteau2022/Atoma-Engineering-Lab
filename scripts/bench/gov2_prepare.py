#!/usr/bin/env python3
# Provenance: written in this repository, 2026-12-25, for PR-GOV-2 (packet GOV-ACT, ONE_MIND.md).
"""Writes the sessions of PR-GOV-2 for scripts/bench/mem_corpus_c3_record.sh, in running order.

The block: the 224 pairs of evidence/harness/governor-live/tasks.txt, whose digest is held here.
The pilot (--pilot): corpus c3's five excluded pilot functions, one pair each, K first on odd ones;
it reads nothing of the block's 56 functions. Session files are corpus c3's (mem_corpus_c3_gen.py),
and flags.txt holds the arm's flags. plan.txt says which session is which.

Usage: gov2_prepare.py REPO OUT_DIR [--pilot]
"""
import hashlib
import importlib.util
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS_SHA = "eb273b0050e8e2e39819633ef55bcddee664b40f30c49e1a72e2a6663d31fcc9"
PAST_SHA = "eb27f416eefe6a092ea7c5e0fea40754babfcf16c7a6e49b9c35bdec250f96a3"
TASKS = "evidence/harness/governor-live/tasks.txt"
PAST = "evidence/harness/governor-acting/past-runs.txt"
K_FLAGS = "--reset-trigger-permille 800 --reset-budget-permille 50"
FLAGS = {"K": K_FLAGS, "A": K_FLAGS + " --governor-acts /c3s/past-runs.txt"}


def generator():
    spec = importlib.util.spec_from_file_location("c3gen", os.path.join(HERE, "mem_corpus_c3_gen.py"))
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    return gen


def held(path, want):
    with open(path, "rb") as fh:
        got = hashlib.sha256(fh.read()).hexdigest()
    if got != want:
        sys.exit(f"{path} is not the file PR-GOV-2 names (sha256 {got})")


def block(repo):
    """({task: item}, [(repeat, task, order)]) of the block's task list."""
    items, pairs = {}, []
    with open(os.path.join(repo, TASKS), encoding="utf-8") as fh:
        for line in fh:
            w = line.split()
            if w[0] == "task":
                items[int(w[1])] = (w[5], int(w[6]), int(w[7]), w[4])
            elif w[0] == "pair":
                pairs.append((int(w[1]), int(w[2]), w[3]))
    return items, pairs


def pilot(repo, gen):
    named = [f for f in gen.pool(repo, []) if (f[0], f[3]) in gen.EXCLUDED_SPLIT]
    if len(named) != len(gen.EXCLUDED_SPLIT):
        sys.exit(f"{len(named)} functions carry the {len(gen.EXCLUDED_SPLIT)} pilot names")
    items = dict(enumerate(named, start=1))
    return items, [(1, t, "KA" if t % 2 else "AK") for t in items]


def main():
    args = sys.argv[1:]
    small = args[2:] == ["--pilot"]
    if len(args) != 2 and not small:
        sys.exit(__doc__.splitlines()[-1])
    repo, out = args[:2]
    if os.path.exists(os.path.join(out, "sessions")):
        sys.exit(f"{out} already holds sessions")
    gen = generator()
    held(os.path.join(repo, TASKS), TASKS_SHA)
    held(os.path.join(repo, PAST), PAST_SHA)
    items, pairs = pilot(repo, gen) if small else block(repo)
    kind = "pilot" if small else "block"
    listing, plan, n = [f"# pr-gov-2: family {kind}, pin {gen.PIN}\n"], [f"om-gov2-plan 1 {kind}\n"], 0
    for repeat, task, order in pairs:
        for arm in order:
            n += 1
            name = f"s{n:03d}"
            d = os.path.join(out, "sessions", name)
            focus, _ = gen.write_session(repo, d, "split", items[task])
            with open(os.path.join(d, "flags.txt"), "w", encoding="utf-8") as fh:
                fh.write(FLAGS[arm] + "\n")
            if arm == "A":
                shutil.copyfile(os.path.join(repo, PAST), os.path.join(d, "past-runs.txt"))
                os.chmod(os.path.join(d, "past-runs.txt"), 0o644)
            listing.append(f"## {name} {focus}\n")
            plan.append(f"{name} task {task} repeat {repeat} arm {arm}\n")
    for name, lines in (("sessions.txt", listing), ("plan.txt", plan), ("split.txt", ["# nothing is fitted here\n"])):
        with open(os.path.join(out, name), "w", encoding="utf-8") as fh:
            fh.write("".join(lines))
    print(f"{kind}: {len(items)} tasks, {len(pairs)} pairs, {n} sessions")


if __name__ == "__main__":
    main()
