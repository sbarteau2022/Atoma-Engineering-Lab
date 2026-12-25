#!/usr/bin/env python3
# Provenance: written in this repository, 2026-12-25, for PR-GOV-2 (packet GOV-ACT, ONE_MIND.md).
"""Writes the sessions of PR-GOV-2 for scripts/bench/mem_corpus_c3_record.sh, in running order.

The block: the 224 pairs of evidence/harness/governor-live/tasks.txt, whose digest is held here.
The pilot (--pilot): corpus c3's five excluded pilot functions, one pair each, K first on odd ones;
it reads nothing of the block's 56 functions. Session files are corpus c3's (mem_corpus_c3_gen.py),
and flags.txt holds the arm's flags. plan.txt says which session is which.

The long pilot (--long): what an early reset costs once a session fills the window. A session is
CHAIN of those five functions one after the other, c3's four steps for each, in one conversation;
the five sessions of an arm leave each function out once. K as above against E, the same with the
trigger of EARLY and no governor: these are the past runs a governor of long work learns from.

The turn-start pilot (--turns): the long pilot's sessions, K against T, which resets at K's trigger inside
a step and at the lower TURN where a step starts, so an early reset interrupts no work. Two repeats.

Usage: gov2_prepare.py REPO OUT_DIR [--pilot|--long|--turns]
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

# One of the governor's 16 options under K's plan: 37,224 tokens in context, where K resets at 72,089.
EARLY = 534
CHAIN = 4
FLAGS["E"] = f"--reset-trigger-permille {EARLY} --reset-budget-permille 50"
# 19,660 tokens in context. Read off the long pilot's five K sessions on paper: ONE_MIND.md 8.4.57.
TURN = 400
FLAGS["T"] = f"{K_FLAGS} --turn-start-reset-permille {TURN}"
WORDS = {4: ("sixteen", "four")}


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


def once(text, old, new):
    if text.count(old) != 1:
        sys.exit(f"corpus c3's wording changed: {old!r}")
    return text.replace(old, new)


def write_chain(repo, gen, d, items):
    """One session of several split tasks: c3's words, each step marked with its task."""
    turns, focus = [], []
    for k, (f, line, n, name) in enumerate(items, start=1):
        fill = dict(f=f, fn=name, line=line, n=n, crate=gen.package(repo, f.split("/")[1]),
                    clone=gen.CLONE, cargo=gen.CARGO, pin=gen.PIN)
        steps = [t.format(**fill) for t in gen.TURNS]
        # The earlier tasks' changes are in the same tree: a review reads its own file's.
        steps[3] = once(steps[3], f"git -C {gen.CLONE} diff", f"git -C {gen.CLONE} diff -- {f}")
        turns += [f"Task {k} of {len(items)}. {t}" for t in steps]
        focus.append(f"split {fill['crate']} {name} {f} {line} {n}")
    steps, tasks = WORDS[len(items)]
    preface = once(gen.PREFACE.format(**fill), "The session has four steps.",
                   f"The session has {steps} steps: the same four for each of {tasks} tasks, one task after the other.")
    os.makedirs(d, exist_ok=True)
    body = "om-loop turns v1\n" + "".join(
        f"turn {n} {len(t.encode()) + 1}\n{t}\n\n" for n, t in enumerate(turns[1:], start=2))
    for name, text in (("task.txt", f"{preface}\n\n{turns[0]}\n"), ("turns.txt", body),
                       ("focus.txt", "\n".join(focus) + "\n")):
        with open(os.path.join(d, name), "w", encoding="utf-8") as fh:
            fh.write(text)
    return "; ".join(focus)


def main():
    args = sys.argv[1:]
    kind = {(): "block", ("--pilot",): "pilot", ("--long",): "long",
            ("--turns",): "turns"}.get(tuple(args[2:]))
    if len(args) < 2 or kind is None:
        sys.exit(__doc__.splitlines()[-1])
    repo, out = args[:2]
    if os.path.exists(os.path.join(out, "sessions")):
        sys.exit(f"{out} already holds sessions")
    gen = generator()
    held(os.path.join(repo, TASKS), TASKS_SHA)
    held(os.path.join(repo, PAST), PAST_SHA)
    items, pairs = block(repo) if kind == "block" else pilot(repo, gen)
    if kind == "long":
        pairs = [(1, t, order.replace("A", "E")) for _, t, order in pairs]
    if kind == "turns":
        pairs = [(n, t, (order if n == 1 else order[::-1]).replace("A", "T")) for n in (1, 2) for _, t, order in pairs]
    listing, plan, n = [f"# pr-gov-2: family {kind}, pin {gen.PIN}\n"], [f"om-gov2-plan 1 {kind}\n"], 0
    for repeat, task, order in pairs:
        for arm in order:
            n += 1
            name = f"s{n:03d}"
            d = os.path.join(out, "sessions", name)
            if kind in ("long", "turns"):
                focus = write_chain(repo, gen, d, [items[(task + k) % len(items) + 1] for k in range(CHAIN)])
            else:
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
