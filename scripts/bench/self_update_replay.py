#!/usr/bin/env python3
"""Trial UPDATE-1: rules for when a harness may change itself, replayed on recorded
outcomes (ONE_MIND 3.7.19).

The outcomes are real and public: agents run on Terminal-Bench tasks, each run passed or
failed by the task's own hidden tests. Runs are grouped by model, so inside a group the
weights are the same and only the harness differs: the kind of change this system may make
to itself. A lineage starts at one harness. Tasks arrive one after another; the version in
force does each one. Changes are proposed one after another, each any harness of the group,
the one in force included (a change that changes nothing). A rule decides which land.

The draw is the replay's: a task at random, then one of the recorded runs of that harness
on that task at random. So the true pass rate of every version is known exactly (its mean
over the 89 tasks), and a landing can be called false: the new version is no better.

Provenance: written for ONE_MIND.md section 3.7.19 (2026-12-26).
Usage: self_update_replay.py table  A.parquet B.parquet OUT.tsv   (needs pyarrow)
       self_update_replay.py run    TABLE.tsv fit|test OUT.txt [LIVES]
       self_update_replay.py rare   TABLE.tsv OUT.txt
       self_update_replay.py skills SELECTED_RUNS.jsonl OUT.txt
"""

import hashlib
import random
import re
import sys
from math import comb
from multiprocessing import Pool

STAKES = (1, 2, 4, 6)
UNIT = 1 << 40
STREAM = 2000
MARKS = (250, 500, 1000, 2000)
START = UNIT * len(STAKES)


def model_name(m):
    m = m.split("@")[0].split("/")[-1].lower().replace(".", "-")
    m = re.sub(r"-20\d{6}$", "", m).replace("-preview", "")
    return m.replace("claude-4-5-sonnet", "claude-sonnet-4-5")


def table(files, out):
    import pyarrow.parquet as pq

    cols = ["trial_id", "task_name", "agent", "model", "reward", "output_tokens"]
    rows = []
    for f in files:
        rows += pq.read_table(f, columns=cols).to_pylist()
    lines = []
    for r in rows:
        assert r["reward"] in (0, 1), r["reward"]
        tokens = r["output_tokens"]
        lines.append("\t".join([model_name(r["model"]), r["agent"].replace(" ", "-"),
                                r["task_name"], str(r["trial_id"]), str(int(r["reward"])),
                                "-" if tokens is None else str(int(tokens))]))
    lines.sort()
    text = "".join(x + "\n" for x in lines)
    open(out, "w").write(text)
    print(len(lines), "runs", hashlib.sha256(text.encode()).hexdigest())


def groups(path):
    """model -> version -> task -> [(passed, tokens)], versions with 400 runs or more on
    all 89 tasks, models with 3 such versions or more."""
    g = {}
    for line in open(path):
        m, a, t, _, ok, tok = line.rstrip("\n").split("\t")
        g.setdefault(m, {}).setdefault(a, {}).setdefault(t, []).append(
            (int(ok), None if tok == "-" else int(tok)))
    tasks = sorted({t for v in g.values() for a in v.values() for t in a})
    out = {}
    for m, v in g.items():
        keep = {a: [r[t] for t in tasks] for a, r in v.items()
                if len(r) == len(tasks) and sum(map(len, r.values())) >= 400}
        if len(keep) >= 3:
            out[m] = keep
    return out


def side(names):
    """Every third model, in order of name, is FIT; the others are TEST."""
    names = sorted(names)
    return names[::3], [n for i, n in enumerate(names) if i % 3]


class World:
    def __init__(self, versions):
        self.names = sorted(versions)
        self.runs = [versions[a] for a in self.names]
        self.truth = [sum(sum(ok for ok, _ in t) / len(t) for t in r) / len(r) for r in self.runs]
        self.tasks = len(self.runs[0])


def sign_test(up, down):
    """The usual one-sided test at 5 %: wins against losses, an even coin if no effect."""
    n = up + down
    return n > 0 and 20 * sum(comb(n, k) for k in range(up, n + 1)) <= 1 << n


def lineage(world, seed, arm, start="any", write=0, better=None):
    """One life under one rule. Returns what was in force and what landed. With `better`
    set, a proposal is better than the version in force with that chance only (as long as
    there is a better one), else it is one that is no better."""
    kind, opt = arm
    pick = random.Random(f"{seed}/changes")
    draw = random.Random(f"{seed}/draws")
    n = len(world.names)
    truth = world.truth
    force = pick.randrange(n)
    if start == "best":
        force = max(range(n), key=lambda v: truth[v])
    first = force
    landed = false = useless = extra = 0
    worth = 0.0
    marks = []
    opened = 0
    earned = 0
    cand = None
    seen_pass, seen = 1, 2
    wait = write

    def proposal():
        if better is None:
            return pick.randrange(n)
        up = [v for v in range(n) if truth[v] > truth[force]]
        rest = [v for v in range(n) if truth[v] <= truth[force]]
        return pick.choice(up if up and pick.random() < better else rest)

    def new():
        nonlocal opened
        opened += 1
        bar = opt["alpha_inverse"] * opened * (opened + 1) if opt.get("life", True) else opt["alpha_inverse"]
        return {"v": proposal(), "k": opened, "held": [UNIT] * 4, "n": 0, "bar": bar}

    def stake(c, num, den):
        c["held"] = [h * (8 * den + s * num) // (8 * den) for h, s in zip(c["held"], opt.get("stakes", STAKES))]
        c["n"] += 1

    def bar_of(c):
        return c["bar"] / (earned + 1) if opt.get("earn") else c["bar"]

    def done(c):
        """1 lands, -1 is given up (it holds less than it started with), 0 goes on."""
        total = sum(c["held"])
        if total >= bar_of(c) * START:
            return 1
        if c["n"] >= opt["cap"] or total * opt["drop"] < START:
            return -1
        return 0

    for t in range(1, STREAM + 1):
        if kind == "never":
            worth += truth[force]
        elif kind == "best":
            force = max(range(n), key=lambda v: truth[v])
            worth += truth[force]
        elif wait:
            worth += truth[force]  # the next change is still being written
            wait -= 1
        elif kind == "exam":
            if cand is None:
                opened += 1
                cand = {"v": proposal(), "n": 0, "d": 0, "p": 0, "tok": 0, "up": 0, "blind": False}
                useless += truth[cand["v"]] <= truth[force]
            q = draw.randrange(world.tasks)
            a = draw.choice(world.runs[force][q])
            b = draw.choice(world.runs[cand["v"]][q])
            worth += truth[force]
            extra += 1
            cand["n"] += 1
            cand["d"] += b[0] - a[0]
            cand["up"] += b[0] > a[0]
            cand["p"] += b[0]
            if a[1] is None or b[1] is None:
                cand["blind"] = True
            else:
                cand["tok"] += b[1] - a[1]
            if cand["n"] == opt["tasks"]:
                cheaper = draw.random() < 0.5 if cand["blind"] else cand["tok"] < 0
                if opt.get("sign"):
                    lands = sign_test(cand["up"], cand["up"] - cand["d"])
                else:
                    lands = cand["d"] > 0 or (cand["d"] == 0 and cand["p"] > 0 and cheaper)
                if lands:
                    landed += 1
                    false += truth[cand["v"]] <= truth[force]
                    force = cand["v"]
                cand = None
                wait = write
        elif kind in ("paired", "live"):
            if cand is None:
                cand = new()
                useless += truth[cand["v"]] <= truth[force]
            q = draw.randrange(world.tasks)
            if kind == "paired":
                a = draw.choice(world.runs[force][q])[0]
                b = draw.choice(world.runs[cand["v"]][q])[0]
                worth += truth[force]
                extra += 1
                stake(cand, b - a, 1)
            else:
                usual = min(15, max(1, 16 * seen_pass // seen))
                to_new = draw.random() < 0.5
                who = cand["v"] if to_new else force
                ok = draw.choice(world.runs[who][q])[0]
                worth += truth[who]
                stake(cand, (16 * ok - usual) * (1 if to_new else -1), 16)
                seen_pass += ok
                seen += 1
            d = done(cand)
            if d:
                if d > 0:
                    landed += 1
                    earned += 1
                    false += truth[cand["v"]] <= truth[force]
                    force = cand["v"]
                cand = None
                wait = write
        if t in MARKS:
            marks.append((worth / t, truth[force], landed, false, opened, useless, extra / t))
    return first, marks


ACCOUNT = {"alpha_inverse": 20, "cap": 400, "drop": 1, "life": False}
ARMS = {
    "never": ("never", {}),
    "best": ("best", {}),
    "today-20": ("exam", {"tasks": 20}),
    "today-50": ("exam", {"tasks": 50}),
    "today-100": ("exam", {"tasks": 100}),
    "sign-test": ("exam", {"tasks": 100, "sign": True}),
    "one-stake": ("paired", {**ACCOUNT, "stakes": (4, 4, 4, 4), "cap": 100, "drop": 1 << 40}),
    "account": ("paired", ACCOUNT),
    "account-life": ("paired", {**ACCOUNT, "life": True}),
    "account-real": ("live", ACCOUNT),
}
TODAY = ("today-20", "today-50", "today-100")
WRITE = 5
DRAWS = 10000


def job(a):
    model, versions, arm, start, write, lives = a
    w = World(versions)
    rows = [lineage(w, f"UPDATE-1/{model}/{i}", ARMS[arm], start, write)[1] for i in range(lives)]
    return (model, arm, start, write), rows


class Got:
    """All lives of all arms; means are over lives, then over models."""

    def __init__(self, g, models, plan, lives):
        self.models = models
        jobs = [(m, g[m], arm, start, write, lives) for start, write in plan for m in models for arm in ARMS]
        with Pool(4) as p:
            self.rows = dict(p.imap_unordered(job, jobs, chunksize=2))

    def by_model(self, arm, start, write, mark, field):
        i = MARKS.index(mark)
        return [sum(r[i][field] for r in self.rows[m, arm, start, write]) / len(self.rows[m, arm, start, write])
                for m in self.models]

    def mean(self, *key):
        v = self.by_model(*key)
        return sum(v) / len(v)

    def gap(self, a, b, start, write, mark, field, show=100):
        """a minus b, with a 95 % interval from drawing the models again."""
        d = [show * (x - y) for x, y in zip(self.by_model(a, start, write, mark, field),
                                            self.by_model(b, start, write, mark, field))]
        rng = random.Random(0x5EED0D01)
        n = len(d)
        means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(DRAWS))
        return sum(d) / n, means[DRAWS // 40], means[DRAWS - DRAWS // 40 - 1]


DELIVERED, FORCE, LANDED, FALSE, OPENED, USELESS, EXTRA = range(7)


def tables(got, plan):
    out = []
    for start, write in plan:
        out.append(f"\nstart: {start}; writing a change takes {write} tasks")
        out.append(f"{'':13s}" + "".join(f"| after {m:<5d}deliv force land false tried  runs " for m in MARKS))
        for arm in ARMS:
            line = f"{arm:13s}"
            for m in MARKS:
                x = [got.mean(arm, start, write, m, f) for f in range(7)]
                line += (f"| {100 * x[0]:16.2f} {100 * x[1]:5.2f} {x[2]:4.1f} {x[3]:5.2f} {x[4]:5.0f} "
                         f"{(1 + x[6]) / x[0]:5.2f} ")
            out.append(line)
    return out


def lines(got):
    """The lines of trial UPDATE-1, decided from the numbers."""
    out = []

    def say(name, parts, ok):
        out.append(f"{name}: {'PASS' if ok else 'NOT SHOWN'}")
        out.extend("   " + p for p in parts)

    def row(label, g):
        return f"{label:42s} {g[0]:+6.2f} [{g[1]:+.2f}, {g[2]:+.2f}]"

    parts, ok = [], True
    for arm in ("account", "account-life", "account-real"):
        fals = tried = 0
        for start in ("any", "best"):
            for m in got.models:
                for r in got.rows[m, arm, start, WRITE]:
                    fals += r[-1][FALSE]
                    tried += r[-1][USELESS]
        parts.append(f"{arm:14s} {fals} of {tried} useless changes landed, {100 * fals / tried:.2f} %")
        ok &= 20 * fals <= tried
    say("A1 at most 5 % of useless changes land", parts, ok)

    def against(name, rivals, start, mark, field, floor=0.0, a="account"):
        parts, ok = [], True
        for b in rivals:
            g = got.gap(a, b, start, WRITE, mark, field)
            parts.append(row(f"{a} - {b}", g))
            ok &= g[1] > floor
        say(name, parts, ok)

    against("A2 it holds what is won: in force after 2000, from the best start", TODAY, "best", 2000, FORCE)
    against("A3 correctness compounds: delivered over 2000 tasks", TODAY, "any", 2000, DELIVERED)
    against("A4 the slow start costs less than 1 point: delivered over 500", TODAY, "any", 500, DELIVERED, -1.0)
    against("A5 where it ends: in force after 2000", TODAY, "any", 2000, FORCE)
    against("A6 against the published forms: delivered over 2000", ("sign-test", "one-stake"), "any", 2000, DELIVERED)
    against("A7 what a lifetime guarantee costs: delivered over 2000", ("account-life",), "any", 2000, DELIVERED)
    against("A8 tested on real work, no extra run: delivered over 2000", ("never",), "any", 2000, DELIVERED, a="account-real")
    return out


def tries(got, g):
    """Runs to an accepted result when a failed run is simply done again, at most three
    times, for the version in force at the end. Assumes tries are independent."""
    out = ["\nup to three independent tries at a task (computed from the recorded pass rate of each task)"]
    for arm in ARMS:
        acc = run = 0.0
        for m in got.models:
            w = World(g[m])
            per = {}
            for v, t in enumerate(w.truth):
                ps = [sum(ok for ok, _ in x) / len(x) for x in w.runs[v]]
                per[round(t, 12)] = (sum(1 - (1 - p) ** 3 for p in ps) / len(ps),
                                     sum(1 + (1 - p) + (1 - p) ** 2 for p in ps) / len(ps))
            rows = got.rows[m, arm, "any", WRITE]
            acc += sum(per[round(r[-1][FORCE], 12)][0] for r in rows) / len(rows) / len(got.models)
            run += sum(per[round(r[-1][FORCE], 12)][1] for r in rows) / len(rows) / len(got.models)
        out.append(f"{arm:13s} accepted {100 * acc:5.2f} %, runs for one accepted result {run / acc:.3f}")
    return out


def run(path, which, out, lives=200):
    g = groups(path)
    fit, test = side(g)
    models = fit if which == "fit" else test
    plan = [(s, w) for w in (5, 0, 20) for s in ("any", "best")]
    got = Got(g, models, plan, lives)
    text = [f"UPDATE-1 {which}: {len(models)} models, {lives} lives each a cell",
            "deliv = true pass rate of the versions that did the tasks so far, force = of the one in force,",
            "land / false = changes landed / that were no better, runs = runs for one accepted result"]
    for m in models:
        w = World(g[m])
        text.append(f"  {m}: " + ", ".join(f"{a} {100 * t:.1f}" for a, t in zip(w.names, w.truth)))
    text += [""] + lines(got) + tables(got, plan) + tries(got, g)
    open(out, "w").write("\n".join(text) + "\n")
    print("\n".join(text))


def rare_job(a):
    model, versions, arm, better, lives = a
    w = World(versions)
    rows = [lineage(w, f"RARE/{model}/{i}", ARMS[arm], "any", WRITE, better)[1] for i in range(lives)]
    return (model, arm, better), rows


def rare(path, out, lives=100):
    """After the trial, exploratory: the same lives when good changes are rare."""
    g = groups(path)
    _, models = side(g)
    arms = ("never", *TODAY, "sign-test", "account", "account-life", "account-real")
    chances = (0.05, 0.10, 0.25)
    with Pool(4) as p:
        got = dict(p.imap_unordered(rare_job, [(m, g[m], a, b, lives) for b in chances for m in models for a in arms],
                                    chunksize=4))
    text = [f"Exploratory, after UPDATE-1: {len(models)} TEST models, {lives} lives each, random start",
            f"{'':14s}" + "".join(f"| after {m:<5d}deliv force land false " for m in (500, 2000))]
    for b in chances:
        text.append(f"a proposal is better than the version in force with chance {b}")
        for arm in arms:
            line = f"  {arm:12s}"
            for m in (500, 2000):
                rows = [r[MARKS.index(m)] for k in models for r in got[k, arm, b]]
                x = [sum(r[f] for r in rows) / len(rows) for f in range(4)]
                line += f"| {100 * x[0]:16.2f} {100 * x[1]:5.2f} {x[2]:4.1f} {x[3]:5.2f} "
            text.append(line)
    open(out, "w").write("\n".join(text) + "\n")
    print("\n".join(text))


def skills(path, out):
    """SkillsBench 1.1: three models with and without the skills written for each task.
    Pairs are met in a random order, no recorded run twice; 1000 orders."""
    import json

    got = {}
    for line in open(path):
        r = json.loads(line)
        got.setdefault(r["model"], {}).setdefault(r["task"], {}).setdefault(r["mode"], []).append(int(r["passed"]))
    text = ["SkillsBench 1.1, skills as one change to the harness: when does the account land it?"]
    for model, tasks in sorted(got.items()):
        both = sorted(t for t, m in tasks.items() if "with" in m and "without" in m)
        rate = {k: sum(sum(tasks[t][k]) / len(tasks[t][k]) for t in both) / len(both) for k in ("with", "without")}
        for new, old in (("with", "without"), ("without", "with")):
            at, gone = [], 0
            for i in range(1000):
                rng = random.Random(f"SKILLS/{model}/{i}")
                pairs = []
                for t in both:
                    a, b = list(tasks[t][old]), list(tasks[t][new])
                    rng.shuffle(a)
                    rng.shuffle(b)
                    pairs += list(zip(a, b))
                rng.shuffle(pairs)
                held, n = [UNIT] * 4, 0
                for a, b in pairs:
                    n += 1
                    held = [h * (8 + s * (b - a)) // 8 for h, s in zip(held, STAKES)]
                    if sum(held) >= 20 * START:
                        at.append(n)
                        break
            at.sort()
            text.append(f"  {model:17s} {new:>7s} for {old:7s} {100 * (rate[new] - rate[old]):+6.1f} points on {len(both)} tasks, "
                        f"{len(pairs)} pairs: lands in {len(at) / 10:.1f} % of orders"
                        + (f", half of them by pair {at[len(at) // 2]}" if at else ""))
    open(out, "w").write("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    if sys.argv[1] == "table":
        table(sys.argv[2:4], sys.argv[4])
    elif sys.argv[1] == "rare":
        rare(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "skills":
        skills(sys.argv[2], sys.argv[3])
    else:
        run(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 200)
