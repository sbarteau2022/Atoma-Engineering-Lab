#!/usr/bin/env python3
"""When may the system change its own state? The evidence account, checked in whole
numbers (ONE_MIND 3.7.19).

A change (a skill, a tool, a policy, a memory) is tried on tasks whose outcome is
checked by something other than its author. On each task the candidate and the version in
force score D = score(candidate) - score(in force), between -1 and 1. The account is

    E <- mean over the stakes j/8 of the products of (1 + (j/8) D)

and the change lands when E reaches 1/a, where a is the candidate's share of a lifetime
allowance. If the change does not help, D has mean at most 0 given all that went before,
so E cannot rise on average and passes 1/a with a chance of at most a, whenever one looks
(Ville 1939; Wald 1945; Waudby-Smith and Ramdas, JRSS-B 2024).

Everything below is exact: whole numbers and fractions, no random draw, no data. The
cases walked prove nothing beyond themselves; the general statements are the short proofs
in the document.

Provenance: written for ONE_MIND.md section 3.7.19 (2026-12-26). The account is the
betting test of the papers named there; no code was taken from them.
Usage: self_update_rule.py
"""

from fractions import Fraction as F
from itertools import product
from math import comb, log

STAKES = (1, 2, 4, 6)  # eighths
UNIT = 1 << 40


def opened(alpha_inverse, k):
    """1/a for the k-th change ever opened: a = 1 / (alpha_inverse k (k+1))."""
    return alpha_inverse * k * (k + 1)


class Account:
    """The account in whole numbers; each step rounds down."""

    def __init__(self):
        self.held = [UNIT] * len(STAKES)

    def see(self, d, parts=1):
        """One checked task; the score difference is d/parts."""
        self.held = [
            h * (8 * parts + s * d) // (8 * parts) for h, s in zip(self.held, STAKES)
        ]

    def total(self):
        return sum(self.held)

    def reaches(self, bar):
        return sum(self.held) >= bar * UNIT * len(STAKES)


def exact(wins, losses):
    """The same account with nothing rounded, for wins and losses in any order."""
    return sum(F(8 + s, 8) ** wins * F(8 - s, 8) ** losses for s in STAKES) / len(STAKES)


def crossing(bar, longest):
    """For each number of losses the fewest wins at which the account reaches the bar."""
    need = []
    wins = 0
    for losses in range(longest + 1):
        while exact(wins, losses) < bar:
            wins += 1
        need.append(wins)
        if wins + losses > longest:
            break
    return need


def landed_by_differing(bar, most, up, down):
    """Chance that the account has reached the bar by the m-th pair that differs, for each
    m <= most, when such a pair is won with up/(up+down). Exact: hits[m] / (up+down)**m."""
    need = crossing(bar, most)
    whole = up + down
    live = {0: 1}  # wins -> ways, among those that have not reached the bar
    hit = 0
    hits = [0]
    for m in range(1, most + 1):
        hit *= whole
        nxt = {}
        for w, n in live.items():
            for a, k in ((w + 1, up), (w, down)):
                lost = m - a
                if lost < len(need) and a >= need[lost]:
                    hit += n * k
                else:
                    nxt[a] = nxt.get(a, 0) + n * k
        live = nxt
        hits.append(hit)
    return hits


def landed(hits, tasks, up, down, whole):
    """The same chance by a number of tasks: a task differs with (up+down)/whole."""
    total = 0
    tie = whole - up - down
    for m in range(tasks + 1):
        total += comb(tasks, m) * tie ** (tasks - m) * hits[m]
    return F(total, whole**tasks)


def tasks_for(bar, up, down, whole, most):
    """Fewest tasks by which the account has landed with 8 chances in 10."""
    hits = landed_by_differing(bar, most, up, down)
    if landed(hits, most, up, down, whole) < F(4, 5):
        return None
    low, high = 0, most
    while high - low > 1:
        mid = (low + high) // 2
        if landed(hits, mid, up, down, whole) >= F(4, 5):
            high = mid
        else:
            low = mid
    return high


def today(tasks, up, down, whole):
    """Chance that today's verdict (KIT-2, K10) says worthy: more passes than the version
    in force, or as many on fewer tokens. A tie is given half: the tokens of two equal
    versions fall either way. (A tie at no pass at all is unworthy; left out, it needs
    every task failed twice.)"""
    tie = whole - up - down
    row = {0: 1}
    for _ in range(tasks):
        nxt = {}
        for d, n in row.items():
            for s, m in ((1, up), (-1, down), (0, tie)):
                nxt[d + s] = nxt.get(d + s, 0) + n * m
        row = nxt
    more = sum(n for d, n in row.items() if d > 0)
    return F(2 * more + row[0], 2 * whole**tasks)


def pc(x):
    return f"{100 * float(x):.1f} %"


def check(name, ok, note=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}{': ' + note if note else ''}")
    if not ok:
        raise SystemExit(1)


def main():
    print("A task is a pair: the same task done by the candidate and by the version in force.")
    print("q = share of pairs with different outcomes, 30 % unless said otherwise.\n")

    # 1. Today's verdict.
    print("1. Today's verdict (more passes, or as many on fewer tokens)")
    for label, up, down in (("no effect", 15, 15), ("5 points worse", 125, 175), ("10 points worse", 10, 20)):
        whole = 1000 if up > 100 else 100
        for tasks in (10, 20, 50):
            p = today(tasks, up, down, whole)
            print(f"   {label:16s} {tasks:3d} tasks: lands {pc(p):>7s} once, "
                  f"{pc(1 - (1 - p) ** 5):>7s} if tried five times")
    check("a change with no effect lands about every second time",
          F(45, 100) < today(20, 15, 15, 100) <= F(1, 2))

    # 2. The account cannot rise on average.
    low = True
    for past in product((-2, -1, 0, 1, 2), repeat=4):
        a = Account()
        for d in past:
            a.see(d, 2)
        for x in (-2, -1, 1, 2):
            for y in (-2, -1, 0, 1, 2):
                # any two outcomes x < 0 < y (or 0) mixed to mean at most zero
                if x >= 0 or y < 0:
                    continue
                p = F(-x, y - x)  # chance of y that makes the mean exactly 0
                b, c = Account(), Account()
                b.held, c.held = list(a.held), list(a.held)
                b.see(y, 2)
                c.see(x, 2)
                low &= p * b.total() + (1 - p) * c.total() <= a.total()
    check("2. after every past of 4 tasks, no outcome with mean 0 raises the account on average", low)

    # 3. Rounding only takes away.
    down_only = True
    for pattern in product((1, -1), repeat=12):
        a = Account()
        for d in pattern:
            a.see(d)
        w = pattern.count(1)
        down_only &= F(a.total(), UNIT * len(STAKES)) <= exact(w, 12 - w)
    a = Account()
    for _ in range(12):
        a.see(1)
    gap = 1 - F(a.total(), UNIT * len(STAKES)) / exact(12, 0)
    check("3. the whole-number account is never above the exact one (4096 patterns)", down_only,
          f"short by {float(gap):.0e} of itself after 12 wins")

    # 4. The chance of a false landing, looking after every task.
    print("4. A change with no effect, looked at after every task, bar 1/a = 20")
    hits = landed_by_differing(20, 400, 15, 15)
    for n in (50, 100, 200, 400):
        p = landed(hits, n, 15, 15, 100)
        print(f"   landed by task {n:3d}: {pc(p)}")
    check("at most 5 % however often one looks", p <= F(1, 20))

    # 5. For life.
    n = 1000
    check("5. the shares 1/(k(k+1)) add up to less than one, so all changes together stay "
          "at the allowance", sum(F(1, k * (k + 1)) for k in range(1, n + 1)) == 1 - F(1, n + 1))
    print(f"   with the bar at 20 for every change instead, 20 useless ones land {float(20 * p):.1f} on "
          f"average, and at least one with {pc(1 - (1 - p) ** 20)}")

    # 6. What it costs.
    print("6. Tasks until a true gain lands in 8 of 10 cases (each task is two runs)")
    print("                bar 20 for   or, for life, by the change's number")
    print("   gain        every change      1st     10th    100th   (bars 40, 2200, 202000)")
    for gain, up, down, whole, most in ((20, 25, 5, 100, 500), (10, 20, 10, 100, 900), (5, 35, 25, 200, 2600)):
        row = [tasks_for(bar, up, down, whole, most) for bar in (20, *(opened(20, k) for k in (1, 10, 100)))]
        row = [str(x) if x else f">{most}" for x in row]
        print(f"   {gain:2d} points  {row[0]:>12s} {row[1]:>8s} {row[2]:>8s} {row[3]:>8s}")

    # 7. What the account is.
    w, l = 14, 5
    bayes = sum(F(8 + s, 16) ** w * F(8 - s, 16) ** l for s in STAKES) / len(STAKES) / F(1, 2) ** (w + l)
    check("7. the account is the Bayes factor of 'wins more often than it loses' against "
          "'an even coin'", bayes == exact(w, l), f"14 wins to 5: {float(bayes):.1f}, or {log(bayes):.2f} nats")


if __name__ == "__main__":
    main()
