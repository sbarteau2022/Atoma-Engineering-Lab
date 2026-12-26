#!/usr/bin/env python3
"""Why the acting governor picks a trigger once a run, and an independent check of its prices.

Provenance: written in this repository for packet GOV-ACT (ONE_MIND.md §8.4.57), 2026-12-25.

Reads the past-runs file and check.txt of scripts/bench/governor_acting.sh.
1. Prices the runs again with its own code and refuses unless every line of check.txt comes out the same.
   Then says what the governor chose, and what one trigger for every run would have cost had it been known.
2. Over 200 seeded splits: the cost of held-out runs under a trigger learned from n runs. Over the first 20 also
   under two rules that were not built, asked at every turn: "turn by turn" resets if that is cheaper over the mean
   number of turns past runs had left; "rent or buy" resets once what the old context has cost since the last reset
   reaches the price of a reset (the break-even rule of LazySweep, arXiv:2612.28038, Algorithm 1, carried over from
   stubbing old results to a full reset; our adaptation, not that paper's code). Both estimate what is read again by
   the mean of past runs. "Best in hindsight" is each run's own cheapest trigger of the list: a bound, not a rule.
A replay on paper: it takes the turns a run made as given, so it cannot say what a shorter context does to them.
Usage: governor_acting_rules.py PAST_RUNS CHECK
"""
import random
import re
import statistics
import sys

WINDOW, OUTPUT, TRIGGER, MIN_RUNS = 131072, 32768, 800, 4


def read(path):
    runs = []
    for line in open(path, encoding="ascii").read().splitlines()[2:]:
        f = line.split()
        if f[0] == "run":
            runs.append([])
        else:
            runs[-1].append(tuple(map(int, f)))
    return runs


def cost(run, trigger, price, report, decide=None):
    """Input cost of a run in thousandths of a token; `decide` replaces the trigger."""
    base = run[0][0]
    context, cached, total, dropped = base, 0, 0, 0
    for i, (prompt, _, again) in enumerate(run):
        if i:
            used = context + run[i - 1][1]
            context += max(0, prompt - run[i - 1][0])
            reset = decide(i, context, base) if decide else used + OUTPUT > trigger and used >= 2 * dropped
            # The loop may reset once a turn after the last readback has completed: every turn here is one. By its
            # trigger it also waits until the context holds twice what the last reset dropped (plan version 24).
            if reset:
                total += price * base + 1000 * report
                dropped = used
                cached = base + report
                context = cached + min(again, max(0, context - base))
        hit = min(cached, context)
        total += price * hit + 1000 * (context - hit)
        cached = context
    return total


def now_or_never(past, price, report):
    def decide(i, context, base):
        left = [len(r) - i for r in past if len(r) > i]
        if not left:
            return False
        turns = statistics.mean(left)
        again = min(statistics.mean(r[i][2] for r in past if len(r) > i), max(0, context - base))
        after = base + report + again
        return price * base + 1000 * (report + again) + turns * price * after < turns * price * context

    return decide


def rent_or_buy(past, price, report):
    paid = [0.0]

    def decide(i, context, base):
        if i == 1:
            paid[0] = 0.0
        again = [r[i][2] for r in past if len(r) > i]
        again = min(statistics.mean(again) if again else 0, max(0, context - base))
        paid[0] += price * max(0, context - base - report - again)
        if context <= base + report or paid[0] < price * base + 1000 * (report + again):
            return False
        paid[0] = 0.0
        return True

    return decide


def main():
    runs = read(sys.argv[1])
    lines = [l for l in open(sys.argv[2], encoding="ascii").read().splitlines() if l.startswith("budget_permille=")]
    if len(lines) != 9:
        sys.exit(f"governor_acting_rules: 9 scored lines expected, {len(lines)} found")
    print(f"runs={len(runs)} turns={sum(map(len, runs))}")
    largest, needs = max(p + c for r in runs for p, c, _ in r), WINDOW * TRIGGER // 1000 - OUTPUT
    print(f"the plan's trigger resets past {needs} tokens in context; the most any run held: {largest}")
    for line in lines:
        v = {k: int(n) for k, n in re.findall(r"(\w+)=(\d+)", line)}
        price, report = v["cached_price_permille"], WINDOW * v["budget_permille"] // 1000
        triggers = [WINDOW * p // 1000 for p in steps(v["budget_permille"])]
        table = [[cost(r, t, price, report) for t in triggers] for r in runs]
        acted = kept = dearer = worst = 0
        for i in range(MIN_RUNS, len(runs)):
            j = pick(table[:i], len(triggers))
            a, b = table[i][j], table[i][0]
            acted, kept, dearer, worst = acted + a, kept + b, dearer + (a > b), max(worst, a * 1000 // b)
        mine = (acted * 1000 // kept, dearer, worst)
        theirs = (v["cost_permille_of_plans"], v["dearer_runs"], v["worst_run_permille"])
        if mine != theirs:
            sys.exit(f"governor_acting_rules: {line}: this script finds {mine}")
        print(f"same as om-loop: budget={v['budget_permille']} price={price} {mine}")
        options, scored = steps(v["budget_permille"]), range(MIN_RUNS, len(runs))
        chosen = [options[pick(table[:i], len(triggers))] for i in scored]
        fixed = [sum(table[i][j] for i in scored) * 1000 // kept for j in range(len(options))]
        j = fixed.index(min(fixed))
        below = f"one step lower {fixed[j + 1]}" if j + 1 < len(fixed) else "it is the least option"
        chose = " ".join(f"{o}x{chosen.count(o)}" for o in options if o in chosen)
        print(f"  chosen: {chose}; best one trigger for all, known afterwards: {options[j]} at {fixed[j]}, {below}")
        final = options[pick(table, len(triggers))]
        t = WINDOW * final // 1000
        resets = sum(any(p + c + OUTPUT > t for p, c, _ in r[:-1]) for r in runs)
        print(f"  learned from all runs: {final}; {resets} of {len(runs)} runs would reset at it")
        rnd = random.Random(7)
        by_n = {n: [] for n in (1, 2, 4, 8, 16, 34)}
        never, rent, late, best = [], [], [], []
        for split in range(200):
            idx = rnd.sample(range(len(runs)), len(runs))
            held = idx[34:]
            whole = sum(table[i][0] for i in held)
            for n, out in by_n.items():
                j = pick([table[i] for i in idx[:n]], len(triggers))
                out.append(sum(table[i][j] for i in held) / whole)
            if split < 20:
                rule = now_or_never([runs[i] for i in idx[:34]], price, report)
                never.append(sum(cost(runs[i], 0, price, report, rule) for i in held) / whole)
                rule = rent_or_buy([runs[i] for i in idx[:34]], price, report)
                rent.append(sum(cost(runs[i], 0, price, report, rule) for i in held) / whole)
                late.append(by_n[34][-1])
                best.append(sum(min(table[i]) for i in held) / whole)
        print("  learned from n runs: " + " ".join(f"{n}:{statistics.mean(x):.3f}" for n, x in by_n.items()))
        print(
            f"  20 splits, 34 past runs: trigger {statistics.mean(late):.3f}, turn by turn {statistics.mean(never):.3f}, "
            f"rent or buy {statistics.mean(rent):.3f}, best in hindsight {statistics.mean(best):.3f}"
        )


def steps(budget):
    """The options of om_harness::agent::trigger_steps: the plan's trigger, then 15 even steps down to the least."""
    least = budget - (-OUTPUT * 1000 // WINDOW) + 1
    out = [TRIGGER]
    for k in range(1, 16):
        v = TRIGGER - (TRIGGER - least) * k // 15
        if v != out[-1]:
            out.append(v)
    return out


def pick(table, n):
    return min(range(n), key=lambda j: (sum(row[j] for row in table) // 1000 // len(table), j))


if __name__ == "__main__":
    main()
