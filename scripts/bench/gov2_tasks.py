#!/usr/bin/env python3
"""Provenance: written in this repository for PR-GOV-2 (ONE_MIND.md §6, packet GOV-ACT), 2026-12-25.

Writes the block's tasks and the order of its sessions, before any model call. The tasks are
every function of corpus c3's split pool at its pin that c3 did not draw (mem_corpus_c3_gen.py
gives the pool, evidence/mem/corpus-c3/sessions.txt what c3 drew). Nothing is chosen by hand.

The order: four repeats, each over all tasks in a shuffle of its own. The two arms of a task run
one after the other. K goes first in two of a task's four repeats and A in the other two; which
two is drawn. One SplitMix64 stream, seeded 0x5EED0C57, draws all of it.

Usage: gov2_tasks.py REPO > evidence/harness/governor-live/tasks.txt
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 0x5EED0C57
TASKS = 56
REPEATS = 4


def generator():
    spec = importlib.util.spec_from_file_location("c3gen", os.path.join(HERE, "mem_corpus_c3_gen.py"))
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    return gen


def drawn_by_c3(listing):
    """(file, line) of every split session of the listing: a name may repeat in a file."""
    out = set()
    for line in listing.splitlines():
        words = line.split()
        if words[:1] == ["##"] and words[2:3] == ["split"]:
            out.add((words[5], int(words[6])))
    return out


def shuffled(mix, items):
    items = list(items)
    for k in range(len(items) - 1):
        j = k + mix.below(len(items) - k)
        items[k], items[j] = items[j], items[k]
    return items


def schedule(mix, tasks):
    """(repeat, task number, arm that goes first) in running order."""
    first = [shuffled(mix, "KKAA") for _ in range(tasks)]
    return [(r + 1, t + 1, first[t][r]) for r in range(REPEATS) for t in shuffled(mix, range(tasks))]


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__.splitlines()[-1])
    repo = sys.argv[1]
    gen = generator()
    check = gen.Mix(20261221)
    if [check.below(176) for _ in range(4)] != gen.PINNED:
        sys.exit("Mix does not match om-reuse's stats::Mix (pinned draws differ)")
    with open(os.path.join(repo, "evidence/mem/corpus-c3/sessions.txt"), encoding="utf-8") as fh:
        used = drawn_by_c3(fh.read())
    pool = gen.pool(repo, gen.EXCLUDED_SPLIT)
    left = [f for f in pool if (f[0], f[1]) not in used]
    if len(left) != TASKS or len(left) + len(used) != len(pool):
        sys.exit(f"the pool holds {len(pool)}, c3 drew {len(used)} and {len(left)} are left, not {TASKS}")
    print(f"om-gov2-tasks 1 pin {gen.PIN} seed {SEED:#x}")
    for n, (path, line, count, name) in enumerate(left, start=1):
        print(f"task {n} split {gen.package(repo, path.split('/')[1])} {name} {path} {line} {count}")
    for repeat, task, arm in schedule(gen.Mix(SEED), len(left)):
        print(f"pair {repeat} {task} {arm}{'A' if arm == 'K' else 'K'}")


if __name__ == "__main__":
    main()
