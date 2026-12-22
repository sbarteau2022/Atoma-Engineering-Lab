# Provenance: written in this repository, packet INT-6, 2026-12-22. Consumer: scripts/bench/ai1_run.py and its sitting.
"""Reads the rows of a PR-AI-1 run: the settings tuning chose, every breach, each cell's figures and the verdict.

    python3 -I -B scripts/bench/ai1_read.py <out dir>

The margin is read from the PR-AI-1 block of ONE_MIND.md and nowhere else. While the owner has not written it no
verdict is printed. Exit 0 when the files could be read, whatever they say; a broken or missing row names itself.
"""
import json
import os
import pathlib
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I leaves the script's folder off the path
from inf1_read import breach, figures, interval  # noqa: E402

ONE_MIND = pathlib.Path(__file__).resolve().parents[2] / "ONE_MIND.md"
SEED, MIN_ROUNDS = 20261222, 5
# Each value PR-AI-1's grid names that om-server has no flag for, by the words the block uses, with the sentence the
# block needs before a verdict over the rest is its verdict.
NOT_EXPOSED = (
    ("page_tokens", "`page_tokens` is not searched: om-server has no flag for it (the MLX executor takes the page of "
                    "its admitting PR-MLX-3 row, the reference executor 16)."),
    ("max_seqs_per_step", "`max_seqs_per_step` is not searched on its own: om-server sets it to `max_running`."),
    ("token_budget", "`token_budget` is not searched: om-server has no flag for it and derives it at attach."),
    ("prefill_chunk", "`prefill_chunk` is not searched: om-server has no flag for it and sets it at attach."),
    ("spare snapshots", "Spare snapshots per running sequence are not searched: om-server has no flag for them "
                        "(`--checkpoint-stride` sets reuse checkpoints under `--prefix dag`, another value)."),
)


def block_of(text):
    """The PR-AI-1 block of ONE_MIND.md."""
    return text.split("<!-- PREREG:PR-AI-1:BEGIN -->")[1].split("<!-- PREREG:PR-AI-1:END -->")[0]


def margin(text):
    """PR-AI-1's margin in percent, or None while the block still shows the owner's blank."""
    block = block_of(text)
    if "⟨owner⟩" in block:
        return None
    found = {float(x) for x in re.findall(r"(?:within|by more than) (\d+(?:\.\d+)?)%", block)}
    if len(found) != 1:
        raise SystemExit("ai1_read: PR-AI-1 states %s as its margin, not one number" % sorted(found))
    return found.pop()


def by_run(raw):
    """{(run, (bytes, streams)): [request, ...]}"""
    rows = {}
    for d in raw:
        name, size, n = d["label"].split()
        rows.setdefault((name, (int(size), int(n))), []).append(d)
    return rows


def over(run, budget):
    """What of this run breaks the memory rule, or None. An unread peak is its own answer, not a pass."""
    if run["oom"]:
        return "out of memory"
    if run["peak_bytes"] is not None and run["peak_bytes"] > budget:
        return "peak %d bytes is over the stated budget %d" % (run["peak_bytes"], budget)
    return None


def cell_figures(env, run, rows, cell):
    """(TTFT ms, decode tok/s, aggregate tok/s) of a cell of a run that stayed inside every rule, else None."""
    asked = rows.get((run["run"], cell), [])
    if (not run["started"] or run["exit"] != 0 or run["peak_bytes"] is None or over(run, env["memory_budget_bytes"])
            or len(asked) != cell[1] or any(breach(d) for d in asked)):
        return None
    return figures(sorted(asked, key=lambda d: d["stream"]))[0]


def choose(env, runs, rows, arm, seed):
    """{cell: setting} with the best decode tok/s among this search's own tuning runs that broke no rule."""
    best = {}
    for run in runs:
        if (run["phase"], run["arm"], run["seed"]) != ("tune", arm, seed):
            continue
        for cell in map(tuple, run["cells"]):
            got = cell_figures(env, run, rows, cell)
            if got and (cell not in best or got[1] > best[cell][0]):
                best[cell] = (got[1], run["setting"])
    return {cell: setting for cell, (_, setting) in best.items()}


def name_of(arm, seed):
    return arm if seed is None else "%s%d" % (arm, seed)


def checked(env, runs, rows):
    """Refuses rows that are missing and scoring runs of a setting tuning did not choose; returns every breach."""
    chosen, breaches = {}, []
    for run in runs:
        name = run["run"]
        cells = [tuple(c) for c in run["cells"]]
        if not run["started"]:
            breaches.append("%s: did not start (exit %s), setting %s" % (name, run["exit"], run["setting"]))
        else:
            for cell in cells:
                asked = rows.get((name, cell), [])
                if len(asked) != cell[1] and not run["client_failures"]:
                    raise SystemExit("ai1_read: %s cell %s: %d request rows, wanted %d" % (name, cell, len(asked), cell[1]))
                breaches += ["%s cell %s stream %s: %s" % (name, cell, d["stream"], breach(d))
                             for d in asked if breach(d)]
            if run["exit"] != 0:
                breaches.append("%s: the server ended with exit %s" % (name, run["exit"]))
            if run["peak_bytes"] is None:
                breaches.append("%s: peak memory was not read" % name)
        breaches += ["%s: %s" % (name, f) for f in run["client_failures"]]
        if over(run, env["memory_budget_bytes"]):
            breaches.append("%s: %s" % (name, over(run, env["memory_budget_bytes"])))
        if run["phase"] != "score" or run["arm"] not in ("G", "R"):
            continue
        key = (run["arm"], run["seed"])
        if key not in chosen:
            chosen[key] = choose(env, runs, rows, *key)
        for cell in cells:
            if chosen[key].get(cell) != run["setting"]:
                raise SystemExit("ai1_read: %s scores %s for cell %s; tuning chose %s"
                                 % (name, run["setting"], cell, chosen[key].get(cell)))
    return breaches


def scored(env, runs, rows, cell):
    """{arm name: {round: figures}} of the scoring runs of a cell, and each arm's gaps between text chunks in ms."""
    got, gaps = {}, {}
    for run in runs:
        if run["phase"] != "score" or list(cell) not in [list(c) for c in run["cells"]]:
            continue
        figure = cell_figures(env, run, rows, cell)
        if figure:
            arm = name_of(run["arm"], run["seed"])
            got.setdefault(arm, {})[run["round"]] = figure
            for d in rows[(run["run"], cell)]:
                gaps.setdefault(arm, []).extend((b - a) / 1e6 for a, b in zip(d["chunk_ns"], d["chunk_ns"][1:]))
    return got, gaps


def read(env, runs, raw, one_mind):
    rows = by_run(raw)
    m = margin(one_mind)
    # A block that states an axis is not searched names it in that sentence, so the sentences are set aside first.
    grid = block_of(one_mind)
    for _, sentence in NOT_EXPOSED:
        grid = grid.replace(sentence, "")
    searched = [word for word, _ in NOT_EXPOSED if word in grid]
    breaches = checked(env, runs, rows)
    out = ["PR-AI-1 %s: engine %s, commit %s" % (env["mode"], env["engine"], env["commit"]),
           "machine: %s" % env["machine"]]
    if env["mode"] == "check":
        out.append("RUNNER CHECK: no figure below has any meaning as a time or as a result about a model.")
    out.append("== axes searched: max_running, edge threads. Not exposed by om-server:")
    out += ["  " + sentence for _, sentence in NOT_EXPOSED]
    out.append("  Not run here: arm A2 (not built), the agent-trace and long-document workloads, a second model.")
    out.append("  Not checked: heat and power state of this machine.")
    out.append("== breaches and failures (%d), none dropped" % len(breaches))
    out += ["  " + b for b in breaches]

    out.append("== wall seconds to reach the setting")
    listen = [r["listen_s"] for r in runs if r["phase"] == "score" and r["arm"] == "A1" and r["started"]]
    if listen:
        out.append("  A1 %.1f (median start to listening)" % statistics.median(listen))
    for arm in sorted({name_of(r["arm"], r["seed"]) for r in runs if r["phase"] == "tune"}):
        own = [r for r in runs if r["phase"] == "tune" and name_of(r["arm"], r["seed"]) == arm]
        out.append("  %s %.1f (%d tuning runs)" % (arm, sum(r["wall_s"] for r in own), len(own)))

    out.append("== cells: medians over rounds; ratio is A1's decode tok/s over the better of G and R")
    judged = []
    for cell in map(tuple, env["cells"]):
        got, gaps = scored(env, runs, rows, cell)
        out.append("cell %d prompt bytes, %d at once" % cell)
        for arm, by_round in sorted(got.items()):
            ttft, decode, total = (statistics.median(f[i] for f in by_round.values()) for i in range(3))
            late = sorted(gaps[arm])
            out.append("  %s rounds %d: TTFT %.1f ms, decode %.2f tok/s, aggregate %.2f tok/s, chunk gap P99 %.2f ms" % (
                arm, len(by_round), ttft, decode, total, late[int(0.99 * (len(late) - 1))]))
        others = {a: v for a, v in got.items() if a not in ("A1", "D")}
        if "A1" not in got or not others:
            judged.append((cell, "NOT SHOWN"))
            out.append("  no ratio: A1 or both searches have no run inside the rules")
            continue
        best = max(others, key=lambda a: statistics.median(f[1] for f in others[a].values()))
        shared = sorted(got["A1"].keys() & others[best].keys())
        ratios = [got["A1"][r][1] / others[best][r][1] for r in shared]
        if not ratios:
            judged.append((cell, "NOT SHOWN"))
            out.append("  no ratio: A1 and %s share no round" % best)
            continue
        low, high = interval(ratios, SEED)
        line = "  A1 over %s: median %.3f, 95%% [%.3f, %.3f], rounds %s" % (
            best, statistics.median(ratios), low, high, " ".join("%.3f" % x for x in ratios))
        if m is not None:
            floor = 1 - m / 100
            said = "NOT SHOWN" if len(ratios) < MIN_ROUNDS else (
                "WITHIN" if low >= floor else "OUTSIDE" if high < floor else "NOT SHOWN")
            judged.append((cell, said))
            line += " " + said
        out.append(line)

    a1 = [r for r in runs if r["phase"] == "score" and r["arm"] == "A1"]
    memory = [r for r in a1 if over(r, env["memory_budget_bytes"])]
    if env["mode"] == "check":
        out.append("VERDICT REFUSED: a runner check is not the test.")
    elif m is None:
        out.append("VERDICT REFUSED: the margin in PR-AI-1 is still the owner's blank (ONE_MIND.md).")
    elif searched:
        out.append("VERDICT REFUSED: PR-AI-1 still searches %s, which om-server does not expose." % ", ".join(searched))
    elif memory:
        out.append("VERDICT: FALSIFIED (memory): %s" % ", ".join(r["run"] for r in memory))
    elif not a1 or any(r["peak_bytes"] is None for r in a1):
        out.append("VERDICT REFUSED: A1 is not shown to stay inside the budget.")
    elif env["rounds"] < MIN_ROUNDS:
        out.append("VERDICT REFUSED: %d rounds, and G-STAT needs %d." % (env["rounds"], MIN_ROUNDS))
    else:
        wide = [(cell, said) for cell, said in judged if cell[1] >= 4]
        for said, word in (("OUTSIDE", "FALSIFIED"), ("NOT SHOWN", "NOT SHOWN")):
            cells = [c for c, s in wide if s == said]
            if cells:
                out.append("VERDICT: %s (cells %s)" % (word, cells))
                break
        else:
            out.append("VERDICT: NOT FALSIFIED (margin %g%%, %d cells at 4 or more at once)" % (m, len(wide)))
    return "\n".join(out) + "\n"


def lines(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def main(out):
    with open(out + "/env.json") as f:
        env = json.load(f)
    return read(env, lines(out + "/runs.jsonl"), lines(out + "/raw.jsonl"), ONE_MIND.read_text())


if __name__ == "__main__":
    print(main(*sys.argv[1:]), end="")
