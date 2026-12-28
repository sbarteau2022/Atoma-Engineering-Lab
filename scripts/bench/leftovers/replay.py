#!/usr/bin/env python3
"""Drafting with no trained weights: tokens per pass of our rule and of the published ones, by replay.

Usage: replay.py FIT.npz[,FIT.npz...] READ.npz[,READ.npz...] BUDGET|PRICES ARM[,ARM...]
       replay.py read RESULT...     every arm's rate by kind, and what `ours` gains over it
       replay.py lines RESULT...    the six pass lines of the trial, held or not; exit 1 if one is not
The files are record.py's. A pass reads the last token and up to BUDGET-1 drafted ones, laid out as a tree (or as one
line for the arms that end in `-line`); the longest drafted path that agrees with the recorded greedy reply is kept and
the pass itself gives one token more. Every arm therefore writes the same reply; only the number of passes differs.
The requests of FIT are replayed first and are not counted: they fill the history and the counts. No model runs, and
nothing is timed. PRICES (`2=1.27,4=1.80,after=0.36`) are measured elsewhere: what a pass of so many tokens costs in
single steps, and what a single step costs more right after a pass, because it could not be queued ahead. With prices
the steps are counted too, and an arm that says how likely its drafts are drafts only what is worth its price.

Arms
  copy    our lane today: the longest repeat in the request's own text, one line, always drafted
  pools   the same proposal, drafted as long as today's rule finds worth its price (om_regulator::balance)
  sssd    SSSD (Marzollo et al., ACL 2026) as CalTree's appendix C states it: repeats of up to 4 tokens in the request
          and in the history, scored by frequency with SSSD's discounts
  tr      Token Recycling (Luo et al., ACL 2025): the 8 likeliest next tokens the model gave after the same token before,
          warm; a fixed tree by rank, sized on FIT. Only rows of kept tokens are recycled, as in CalTree's replay
  logit   LogitSpec (Liu et al., ACL Findings 2026): a repeat of the next token, then the runner-ups of the last row,
          each with its repeat, cut to 4, 3 or 1 tokens by rank
  lr      CalTree-LR's idea (Wang et al., arXiv 2612.31111): a logistic model of acceptance, fitted on FIT, over the
          candidates of `ours`. It has trained weights, so it is a reference here and not a candidate
  ours    every candidate of the request, the history and the recycled rows; acceptance is counted, not trained: a table
          from what is known of a token (length and share of its repeats, whether the last row ranked it) to how often
          such a token was right, the finer entry leaning on the coarser one by LEAN chances
  no-history, no-votes, no-rows   `ours` without the history, the last row's runner-ups or the recycled rows

Provenance: written in this repository for trial LEFTOVERS-1 (ONE_MIND.md section 3.7.20), 2026-12-28.
"""

import collections
import heapq
import math
import os
import sys

import numpy as np

ORDER = 8       # longest repeat looked for, tokens
FAN = 6         # tokens each source may offer at one place
DEEP = 12       # longest drafted path
LEAN = 8        # chances the coarser count is worth
START = 0.05    # acceptance of a kind never seen
OURS = {"ours": (1, 1, 1), "no-history": (0, 1, 1), "no-votes": (1, 0, 1), "no-rows": (1, 1, 0), "lr": (1, 1, 1)}


def load(path):
    z = np.load(path)
    out, a, b = [], 0, 0
    for p, r in zip(z["prompt_len"], z["reply_len"]):
        out.append((z["prompt"][a:a + p].tolist(), z["top"][b:b + r].tolist(), z["lp"][b:b + r].tolist()))
        a, b = a + p, b + r
    return out


class Repeats:
    """What followed each run of up to ORDER tokens: token -> (times, last place)."""

    def __init__(self):
        self.after = [{} for _ in range(ORDER + 1)]

    def add(self, text, at):
        for m in range(1, min(ORDER, at) + 1):
            seen = self.after[m].setdefault(tuple(text[at - m:at]), {})
            seen[text[at]] = (seen.get(text[at], (0, 0))[0] + 1, at)

    def longest(self, tail):
        for m in range(min(ORDER, len(tail)), 0, -1):
            seen = self.after[m].get(tuple(tail[-m:]))
            if seen:
                return m, seen
        return 0, {}


def best(seen, fan):
    return sorted(seen.items(), key=lambda x: (-x[1][0], -x[1][1]))[:fan]


class Text:
    """The request being answered and everything answered before it."""

    def __init__(self):
        self.history, self.rows = Repeats(), {}

    def open(self, prompt):
        self.own, self.text = Repeats(), list(prompt)
        for at in range(1, len(prompt)):
            self.own.add(self.text, at)

    def take(self, row):
        self.rows[self.text[-1]] = row[:8]
        self.text.append(row[0])
        self.own.add(self.text, len(self.text) - 1)

    def close(self):
        for at in range(1, len(self.text)):
            self.history.add(self.text, at)


class Paths(list):
    odds = ()


def grow(budget, line, expand):
    """The budget-1 likeliest paths, best first; `line` keeps only the likeliest child of each. Ties: first offered."""
    kept, heap, n = Paths(), [], 0
    kept.odds = []

    def offer(path, p):
        nonlocal n
        children = expand(path)
        for q, token in children[:1] if line else children:
            n += 1
            heapq.heappush(heap, (-p * q, n, path + (token,)))

    offer((), 1.0)
    while heap and len(kept) < budget - 1:
        p, _, path = heapq.heappop(heap)
        kept.append(path)
        kept.odds.append(-p)
        if len(path) < DEEP:
            offer(path, -p)
    return kept


class Copy:
    sure = False  # whether the arm's odds are measured rates of being right
    made = None  # what the arm offered at the last draft, given back to `learn` once the text there is written

    def __init__(self, line):
        self.line = True

    def draft(self, t, top, lp, budget):
        path = []
        while len(path) < budget - 1:
            m, seen = t.own.longest((t.text[-ORDER:] + path)[-ORDER:])
            if not m:
                break
            path.append(max(seen.items(), key=lambda x: x[1][1])[0])
        return [tuple(path[:i + 1]) for i in range(len(path))]

    def learn(self, truth, made):
        pass


class Pools(Copy):
    """om_regulator::balance over the same proposal: how often its first n tokens were right, by the longest match
    (1, 2, 3, 4 to 5, 6 to 7, 8 or more; the served rule parts 1 to 3 no further, and parts matches above 8, which are
    not looked for here) and by how its matches vote (one alone, all agreeing, split). The leak is held at 1/512."""

    sure = True

    def __init__(self, line):
        self.line, self.held = True, {}

    def draft(self, t, top, lp, budget):
        plan = super().draft(t, top, lp, DEEP + 1)
        out, self.made = Paths(plan[:budget - 1]), None
        if out:
            m, seen = t.own.longest(t.text[-ORDER:])
            votes = [c for c, _ in seen.values()]
            kind = min(m, 4) + (m >= 6) + (m >= 8), 0 if sum(votes) == 1 else 1 if len(votes) == 1 else 2
            self.made = kind, plan
            mass, right = self.held.get(kind, (0, [0] * DEEP))
            out.odds = [r / mass if mass else 0 for r in right[:len(out)]]
        return out

    def learn(self, truth, made):
        if made:
            kind, plan = made
            mass, right = self.held.get(kind, (0, [0] * DEEP))
            good = [n < len(plan) and plan[n] == tuple(truth[:n + 1]) for n in range(DEEP)]
            self.held[kind] = mass * 511 / 512 + 1, [r * 511 / 512 + g for r, g in zip(right, good)]


class Sssd(Copy):
    def __init__(self, line):
        self.line = line

    def draft(self, t, top, lp, budget):
        fan, deep = {2: (3, 1), 4: (3, 3), 8: (5, 5)}.get(budget, (5, 6))
        tail, score = t.text[-4:], {(): 1.0}
        walks = {(): [(t.own, k, 1.0, 0.6 + 0.1 * k, 8 - k) for k in range(1, len(tail) + 1)]}
        for k in range(len(tail), 0, -1):
            seen = t.history.after[k].get(tuple(tail[-k:]), {})
            if sum(c for c, _ in seen.values()) >= 50 or k == 1:
                walks[()].append((t.history, k, 1.0, 1.0, deep))
                break

        def expand(path):
            found, after = {}, collections.defaultdict(list)
            for store, k, p, discount, limit in walks.pop(path, []):
                m = k + len(path)
                if m > ORDER or len(path) >= limit:
                    continue
                seen = store.after[m].get(tuple((tail + list(path))[-m:]), {})
                total = sum(c for c, _ in seen.values())
                for token, (c, _) in best(seen, fan):
                    q = p * c / total * discount
                    found[token] = max(found.get(token, 0), q)
                    after[token].append((store, k, q, discount, limit))
            for token, w in after.items():
                walks[path + (token,)] = w
                score[path + (token,)] = found[token]
            return sorted(((q / score[path], token) for token, q in found.items()), key=lambda x: -x[0])[:fan]

        return grow(budget, self.line, expand)


class Recycle(Copy):
    def __init__(self, line):
        self.line, self.right, self.seen = line, [0] * 8, 1

    def draft(self, t, top, lp, budget):
        self.made = t.rows.get(t.text[-1])
        rate = [r / self.seen for r in self.right]
        return grow(budget, self.line, lambda path: [
            (rate[j], token) for j, token in enumerate(t.rows.get(path[-1] if path else t.text[-1], []))])

    def learn(self, truth, made):
        if made:
            self.seen += 1
            if truth[0] in made:
                self.right[made.index(truth[0])] += 1


class Logit(Copy):
    def draft(self, t, top, lp, budget):
        kept, tail = [], t.text[-3:]

        def repeat(head, n):
            path = list(head)
            for m in range(3, 0, -1):
                key = (tail + path)[-m:]
                if t.own.after[m].get(tuple(key)):
                    while len(path) < n and t.own.after[m].get(tuple((tail + path)[-m:])):
                        path.append(max(t.own.after[m][tuple((tail + path)[-m:])].items(), key=lambda x: x[1][1])[0])
                    break
            return path

        def keep(path, frm):
            for i in range(frm, len(path)):
                if len(kept) < budget - 1 and tuple(path[:i + 1]) not in kept:
                    kept.append(tuple(path[:i + 1]))

        keep(repeat([], 8), 0)
        for rank, token in enumerate(top[1:]):
            if len(kept) >= budget - 1:
                break
            keep(repeat([token], 4 if rank < 8 else 3 if rank < 32 else 1), 0)
        return kept


def length(m):
    return min(m, 3) if m < 5 else 4 if m < 8 else 5


def shared(seen, token):
    total = sum(c for c, _ in seen.values())
    f = seen[token][0] / total
    return (1 if 3 * f <= 1 else 2 if 3 * f <= 2 else 3 if f < 1 else 4) + (4 if f == 1 and total >= 3 else 0)


class Counted:
    """`ours`, and `lr` over the same candidates."""

    sure = True

    def __init__(self, line, use, fitted=False):
        self.line, self.use, self.fitted = line, use, fitted
        self.table, self.w, self.keep = {}, None, None

    def rate(self, kinds):
        p = START
        for kind in kinds:
            right, chances = self.table.get(kind, (0, 0))
            p = (right + LEAN * p) / (chances + LEAN)
        return p

    def draft(self, t, top, lp, budget):
        history, votes, rows = self.use
        said = {token: 1 if p < 3000 else 2 if p < 5000 else 3 if p < 7000 else 4 if p < 9000 else 5 if p < 11000 else 6
                for token, p in zip(top[1:], lp[1:])} if votes else {}
        level = dict(zip(top[1:], lp[1:])) if votes else {}
        self.made = []

        def expand(path):
            tail, deep = (t.text[-ORDER:] + list(path))[-ORDER:], min(len(path) + 1, 3)
            known = {}
            for at, store in ((0, t.own), (2, t.history)) if history else ((0, t.own),):
                m, seen = store.longest(tail)
                for token, (c, last) in best(seen, FAN):
                    known.setdefault(token, [0] * 5)[at:at + 2] = [length(m), shared(seen, token)]
            if rows:
                for j, token in enumerate(t.rows.get(tail[-1], [])[:FAN]):
                    known.setdefault(token, [0] * 5)[4] = 1 if j == 0 else 2 if j < 3 else 3
            if deep == 1:
                for token in top[1:4] if votes else []:
                    known.setdefault(token, [0] * 5)
            out = []
            for token, (a, b, c, d, e) in known.items():
                r, two = said.get(token, 0), min(deep, 2)
                kinds = [(0, a, b, two), (1, a, b, c, d, two), (2, a, b, c, d, r, two)] if a or c else [(3, e, r, two)]
                kinds.append((4, a, b, c, d, r, e, deep))
                if self.fitted:
                    fact = np.zeros(34)
                    fact[0] = 1
                    fact[[a, 6 + b]] = 1
                    fact[[15 + c - (c > 0), 19 + d]] = (c > 0, d > 0)
                    fact[27 + e] = e > 0
                    fact[31] = level.get(token, 20000) / 10000
                    fact[32:34] = (deep == 2, deep == 3)
                    kinds = fact
                    p = 1 / (1 + math.exp(-float(fact @ self.w))) if self.w is not None else 1 / (2 + len(out))
                else:
                    p = self.rate(kinds)
                out.append((p, token, kinds))
            out.sort(key=lambda x: -x[0])
            self.made.append((path, out))
            return [(p, token) for p, token, _ in out]

        return grow(budget, self.line, expand)

    def learn(self, truth, made):
        """Every offer whose path held is a chance, drafted or not."""
        for path, offers in made:
            if len(path) < len(truth) and tuple(truth[:len(path)]) == path:
                for _, token, kinds in offers:
                    right = token == truth[len(path)]
                    if self.fitted:
                        if self.keep is not None:
                            self.keep.append((kinds, right))
                        continue
                    for kind in kinds:
                        r, c = self.table.get(kind, (0, 0))
                        self.table[kind] = (r + right, c + 1)


class Prices:
    def __init__(self, text):
        table = dict(x.split("=") for x in text.split(","))
        self.after = float(table.pop("after", 0))
        self.of = {1: 1.0, **{int(rows): float(cost) for rows, cost in table.items()}}
        self.most = max(self.of)
        self.tokens = self.steps = 0
        self.single = True

    def rows(self, n):
        return min(r for r in self.of if r >= n)

    def choose(self, paths):
        """The number of rows whose expected tokens are worth most, a step being worth the tokens it has brought so far.
        Leaving the queued single steps is charged on the way in, so staying out of them is not charged again."""
        pace = max(1.0, self.tokens / self.steps if self.steps else 1.0)
        best, worth, total = 1, 1 - pace, 1.0
        for n, p in enumerate(paths.odds, 2):
            total += p
            if n in self.of or n == len(paths) + 1:
                w = total - pace * (self.of[self.rows(n)] + self.after * self.single)
                if w > worth:
                    best, worth = n, w
        return best

    def pay(self, rows, tokens):
        self.steps += self.of[self.rows(rows)] + self.after * (self.single and rows > 1)
        self.single = rows == 1
        self.tokens += tokens


def replay(arm, t, requests, budget, prices=None):
    """Of each request: tokens, passes and, with prices, steps."""
    out = []
    for prompt, top, lp in requests:
        passes, before = 0, prices.steps if prices else 0
        t.open(prompt)
        t.take(top[0])
        i, open_ = 1, collections.deque()
        while i < len(top):
            paths = arm.draft(t, top[i - 1], lp[i - 1], budget)
            if prices and arm.sure:
                del paths[prices.choose(paths) - 1:]
            paths = set(paths)
            assert len(paths) < budget
            truth = [row[0] for row in top[i:i + DEEP + 1]]
            a = 0
            while a < len(truth) and tuple(truth[:a + 1]) in paths:
                a += 1
            took = min(a + 1, len(top) - i)
            open_.append((i + len(truth), truth, arm.made))
            for row in top[i:i + took]:
                t.take(row)
            if prices:
                prices.pay(len(paths) + 1, took)
            i, passes = i + took, passes + 1
            while open_ and open_[0][0] <= i:
                arm.learn(*open_.popleft()[1:])
        t.close()
        out.append((len(top) - 1, passes, round(prices.steps - before, 2) if prices else passes))
    return out


def make(name, line):
    base = name[:-5] if name.endswith("-line") else name
    if base in OURS:
        return Counted(line, OURS[base], base == "lr")
    return {"copy": Copy, "pools": Pools, "sssd": Sssd, "tr": Recycle, "logit": Logit}[base](line)


def fit(arm, sets, budget):
    """Two rounds, as CalTree: labels from trees of a plain order, then from the fitted model's own trees."""
    for _ in range(2):
        arm.keep = []
        replay(arm, Text(), sets, budget)
        x, y = np.array([k for k, _ in arm.keep]), np.array([r for _, r in arm.keep], float)
        arm.keep = None
        w = np.zeros(x.shape[1])
        for _ in range(30):
            p = 1 / (1 + np.exp(-(x @ w)))
            h = (x * (p * (1 - p))[:, None]).T @ x + 1e-3 * np.eye(len(w))
            w += np.linalg.solve(h, x.T @ (y - p) - 1e-3 * w)
        arm.w = w


def rates(paths):
    """(price, arm) -> kind or `mean` -> tokens per step (per pass without prices): the rate read, then the 10,000 rates
    from drawing the requests of every kind again. The same draws serve every arm."""
    got = collections.defaultdict(dict)
    for path in paths:
        for line in open(path):
            arm, price, kind, *_ = line.split()
            got[price, arm][kind.split("-")[0]] = np.array([x.split(":") for x in line.split(" each ")[1].split()], float)
    draw = np.random.default_rng(20261228)
    kinds = sorted({k for sets in got.values() for k in sets})
    again = {}
    for kind in kinds:
        n = {len(sets[kind]) for sets in got.values()}
        assert len(n) == 1, (kind, n)
        again[kind] = draw.integers(0, min(n), (10000, min(n)))
    rate = {}
    for key, sets in got.items():
        assert sorted(sets) == kinds, (key, sorted(sets))
        each = {k: np.r_[x[:, 0].sum() / x[:, 2].sum(), x[again[k], 0].sum(1) / x[again[k], 2].sum(1)] for k, x in sets.items()}
        rate[key] = {**each, "mean": sum(each.values()) / len(kinds)}
    return kinds, rate


def gain(rate, price, mine, other, kind="mean"):
    """How much more `mine` brings, in per cent: read, and the 95 % interval."""
    g = 100 * (rate[price, mine][kind] / rate[price, other][kind] - 1)
    return g[0], *np.percentile(g[1:], (2.5, 97.5))


def lines(paths):
    kinds, rate = rates(paths)
    m1, = [p for p in {p for p, _ in rate} if "4=1.80" in p]
    held = []

    def line(name, parts):
        held.append(all(ok for ok, _ in parts))
        print("%s %s" % (name, "HOLDS" if held[-1] else "FAILS"))
        for ok, text in parts:
            print("  %s %s" % ("ok " if ok else "NOT", text))

    def over(price, mine, other, sign=1):
        g = gain(rate, price, mine, other)
        return sign * g[1 if sign > 0 else 2] > 0, "%s: %s over %s, mean %+.1f %% (%+.1f to %+.1f)" % (price, mine, other, *g)

    def every(price, mine, other):
        worst = min((gain(rate, price, mine, other, k)[0], k) for k in kinds)
        return worst[0] > 0, "%s: %s over %s in every kind, least %s %+.1f %%" % (price, mine, other, worst[1], worst[0])

    line("L1 new text", [(rate[b, "ours"]["chat"][0] >= bar, "%s: ours on chat %.3f, bar %.2f" % (
        b, rate[b, "ours"]["chat"][0], bar)) for b, bar in (("4", 1.25), ("8", 1.33))])
    line("L2 published", [f(b, "ours", other) for b in "248" for other in ("sssd", "tr", "logit") for f in (every, over)])
    line("L3 one line", [p for b in "248" for p in (every(b, "ours-line", "copy"), over(b, "ours-line", "copy"),
                                                  over(b, "ours-line", "sssd-line"))])
    low = min((rate[m1, "ours-line"][k][0], k) for k in kinds)
    line("L4 worth its price", [over(m1, "ours-line", "pools"), every(m1, "ours-line", "pools"),
                                (low[0] >= 1, "%s: ours-line tokens a step, least %s %.3f" % (m1, low[1], low[0]))])
    g = gain(rate, "4", "ours", "lr")
    line("L5 counts do as well as a fit", [(g[0] >= -2, "4: ours over lr, mean %+.1f %% (%+.1f to %+.1f), bar -2" % g)])
    line("L6 every source earns its place", [over("4", arm, "ours", -1) for arm in ("no-history", "no-votes", "no-rows")])
    return 0 if all(held) else 1


def read(paths):
    kinds, rate = rates(paths)
    for price in dict.fromkeys(p for p, _ in rate):
        print("PRICE", price)
        for (p, arm), r in rate.items():
            if p != price:
                continue
            print("  %-14s %s" % (arm, "  ".join("%s %.3f" % (k, r[k][0]) for k in [*kinds, "mean"])))
            for mine in ("ours", "ours-line"):
                if (p, mine) in rate and arm != mine:
                    print("    %-9s over it, %%: %s" % (mine, "  ".join("%s %+.1f (%+.1f to %+.1f)" % (
                        k, *gain(rate, p, mine, arm, k)) for k in [*kinds, "mean"])))


def main():
    if sys.argv[1:2] == ["read"]:
        return read(sys.argv[2:])
    if sys.argv[1:2] == ["lines"]:
        return lines(sys.argv[2:])
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    first = [r for path in sys.argv[1].split(",") if path for r in load(path)]
    price = "=" in sys.argv[3]
    for name in sys.argv[4].split(","):
        arm, t = make(name, name.endswith("-line")), Text()
        prices = Prices(sys.argv[3]) if price else None
        budget = prices.most if price else int(sys.argv[3])
        if getattr(arm, "fitted", False):
            fit(arm, first, budget)
        replay(arm, t, first, budget, prices)
        for path in sys.argv[2].split(","):
            child = os.fork()  # each file is read from the state FIT left, not from the one before it
            if child:
                assert os.waitpid(child, 0)[1] == 0, path
                continue
            got = replay(arm, t, load(path), budget, prices)
            tokens, passes, steps = map(sum, zip(*got))
            print("%-12s %-26s %-10s tokens %d passes %d tokens_per_pass %.3f tokens_per_step %.3f each %s" % (
                name, sys.argv[3], path.rsplit("/", 1)[-1][:-4], tokens, passes, tokens / passes, tokens / steps,
                " ".join("%d:%d:%g" % x for x in got)), flush=True)
            os._exit(0)


if __name__ == "__main__":
    sys.exit(main())
