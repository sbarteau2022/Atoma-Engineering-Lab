#!/usr/bin/env python3
"""What a lower reset trigger would cost where a user turn starts, on paper.

Provenance: written in this repository for packet GOV-ACT (ONE_MIND.md §8.4.57), 2026-12-25.
Usage: turn_start_paper.py PAST_RUNS SESSIONS
PAST_RUNS is what `om-loop past-runs` wrote of the long pilot, SESSIONS its sessions folder.
Takes the runs of the plan's own trigger (800 permille), reads from the recorded requests which step
of which task each model call belongs to, and replays each run's token counts under other triggers:
  any    a lower trigger at every request, the next reset at twice what the last one dropped
  turn   a lower trigger only where a user turn starts, with no such wait; elsewhere the plan's
  task   the same, only where the next task starts
A run's turns are taken as given but for EXTRA requests charged after a reset inside a task, since live
workers looked at their work again. Cost: input tokens in thousands, a cached one at a tenth of a new one.
"""
import glob
import json
import os
import re
import sys

WINDOW, OUTPUT, REPORT, PLAN, CACHED = 131072, 32768, 6553, 800, 100
STEP = re.compile(r"\s*Task (\d+) of \d+\. Step (\d+)")
TRIGGERS = (534, 440, 400, 360, 320, 300)


def steps_of(session):
    """[(prompt tokens, (task, step))] of the session's answered requests, in order."""
    rows, step = [], (1, 1)
    for path in sorted(glob.glob(os.path.join(session, "record/exchanges/*.request.json"))):
        try:
            with open(path.replace(".request.json", ".response.body"), encoding="utf-8") as f:
                usage = json.load(f).get("usage")
        except (OSError, ValueError):
            continue
        if not usage:
            continue
        with open(path, encoding="utf-8") as f:
            for m in json.load(f)["messages"]:
                text = m["content"] if isinstance(m["content"], str) else json.dumps(m["content"])
                found = STEP.match(text) if m["role"] == "user" else None
                if found:
                    step = max(step, (int(found[1]), int(found[2])))
        rows.append((usage["prompt_tokens"], step))
    return rows


def past_runs(path):
    """[(trigger tokens, [(prompt, completion, again)])] of a version 3 file."""
    runs = []
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    if lines[0] != "om-past-runs 3":
        sys.exit("turn_start_paper: not a version 3 past-runs file")
    for line in lines[2:]:
        if line.startswith("run "):
            runs.append((int(line.split()[4]), []))
        else:
            runs[-1][1].append(tuple(map(int, line.split())))
    return runs


def cost(turns, steps, trigger, where, extra):
    """(cost in thousandths of a token, resets) of one run under `trigger`."""
    base = ctx = turns[0][0]
    cached = total = dropped = resets = 0
    for i, (prompt, _, again) in enumerate(turns):
        if i:
            before = turns[i - 1]
            used = ctx + before[1]
            ctx += max(0, prompt - before[0])
            new_task = steps[i][0] != steps[i - 1][0]
            here = {"any": True, "turn": steps[i] != steps[i - 1], "task": new_task}[where]
            early = here and (used + OUTPUT) * 1000 > trigger * WINDOW
            if where == "any":
                early = early and used >= 2 * dropped
            due = (used + OUTPUT) * 1000 > PLAN * WINDOW and used >= 2 * dropped
            if early or due:
                total += CACHED * base + 1000 * REPORT
                cached, resets = base + REPORT, resets + 1
                # A reset only a step's start asked for leaves the bar inside a step as it was.
                dropped = used if due or where == "any" else dropped
                ctx = cached + min(again, ctx - base)
                total += 0 if new_task else extra * CACHED * ctx
        held = min(cached, ctx)
        total += CACHED * held + 1000 * (ctx - held)
        cached = ctx
    return total, resets


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    plan = [turns for trigger, turns in past_runs(sys.argv[1]) if trigger == PLAN * WINDOW // 1000]
    sessions = [steps_of(d) for d in sorted(glob.glob(os.path.join(sys.argv[2], "s[0-9][0-9][0-9]")))]
    runs = []
    for turns in plan:
        same = [s for s in sessions if [p for p, _ in s] == [t[0] for t in turns]]
        if len(same) != 1:
            sys.exit(f"turn_start_paper: a run of {len(turns)} turns has {len(same)} sessions")
        runs.append((turns, [step for _, step in same[0]]))
    if not runs:
        sys.exit("turn_start_paper: no run of the plan's trigger")
    print(f"runs={len(runs)} turns={sum(len(t) for t, _ in runs)}; mean cost in thousands/mean resets")

    def cell(trigger, where, extra):
        got = [cost(t, s, trigger, where, extra) for t, s in runs]
        n = len(got)
        return f"{sum(c for c, _ in got) / n / 1e6:.0f}/{sum(r for _, r in got) / n:.1f}"

    for extra in (0, 10, 20):
        print(f"extra requests after a reset inside a task: {extra}")
        print(f"  plan {PLAN}: {cell(PLAN, 'any', extra)}")
        for where in ("any", "turn", "task"):
            print(f"  {where:4} " + " ".join(f"{t}:{cell(t, where, extra)}" for t in TRIGGERS))


if __name__ == "__main__":
    main()
