#!/usr/bin/env python3
# Provenance: written in this repository, 2026-12-25, by the author of draft PR-GOV-2 (ONE_MIND.md section 6,
# packet GOV-ACT) before any session of the block. Whoever freezes the block may replace this reading.
"""Reads the sessions scripts/bench/gov2_record.sh recorded and decides PR-GOV-2's lines.

  counted     a session with a RUN.txt whose loop the upstream did not stop. A task with a session missing
              leaves both arms; more than 6 such tasks: INCONCLUSIVE.
  accepted    the loop ended Finished, or TurnsDone (it answered its last step and did not call finish), its
              chain replays, and the four outside checks passed. Until 2026-12-25 only Finished counted, c3's
              rule; the count by that rule is printed beside it.
  input cost  over the relay's replies with status 200: prompt tokens not cached, plus a tenth of the cached.
              A task with a 200 reply that reports no usage or no cached count leaves P1 in both arms; more
              than 6 such tasks: P1 is void and the verdict INCONCLUSIVE.
              A call the worker made to the relay past the loop is in the cost, and its number is printed.
  model       a reply that names another model than the block's: INCONCLUSIVE.
  validity    at least half of A's counted sessions reset at least once, else INCONCLUSIVE.
  P1          cost of all of an arm's sessions over its accepted ones, A over K: holds when the 95 % upper end
              is below 1, else falsified.
  P2          share accepted, A minus K: falsified when the point is minus 10 points or worse or the one-sided
              95 % upper end is below 0; else holds when the one-sided lower end is minus 10 points or better;
              else open.
  P3          each A session: the chain replays, om-loop priced the governor's choice again, its first request
              as the relay forwarded it equals K's on the same task byte for byte (om-loop's own request also
              holds the relay's lane, a number of the run), and no request holds the governor's receipt or a
              path in the session's record (its shell stands in run/work). One failure falsifies it.
  verdict     INCONCLUSIVE as above; FAIL when a line is falsified; PASS when all three hold; else INCONCLUSIVE.

Intervals: paired bootstrap over tasks, 10,000 draws, SplitMix64 seeded 0x5EED0C57; an end at share a is the
(a * draws)-th value from that side. A draw in which an arm accepted nothing counts as an infinite cost.

The long pilot (gov2_prepare.py --long) is read the same way, without P3 and without a verdict: its arm E, read
in A's place, resets early by a fixed trigger and holds no governor, and a session's acceptance needs the four
checks of every crate it worked in. So is the turn-start pilot (--turns), whose arm T stands in A's place.

Usage: gov2_read.py OUT_DIR    (exit 0 with the lines; exit 2 and the reason on what it cannot read)
"""
import collections
import datetime
import glob
import hashlib
import importlib.util
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 0x5EED0C57
DRAWS = 10_000
MARGIN = 0.10
MAX_LOST = 6
MODEL = "Beam-1.0-501B-A23B"
RECORD = re.compile(rb"/c3s/out/(?!run/(?:work|shell-tmp)\b)[\w.]")
# The arm of a pilot without a governor, read in A's place.
FIXED = {"long": "E", "turns": "T"}
PLAN = re.compile(r"^(s\d+) task (\d+) repeat (\d+) arm ([KAET])$")
STOPPED = re.compile(r"^outcome: ModelFailed\((RateLimited|ServerError|Connection|TimedOut|Auth)\)$", re.M)
ACTED = re.compile(r"^governor: acted, reset_trigger_permille=(\d+) \(the plan's: 800\), "
                   r"priced again from past-runs\.txt, receipt=([0-9a-f]{64})$", re.M)
RESET = re.compile(r"^reset: number=\d+ turn=(\d+) report_bytes=(\d+) ", re.M)
RESET_FAULT = re.compile(r"^fault: turn=(\d+) site=Reset \{ number: \d+ \} text=", re.M)


class Refused(Exception):
    pass


def text(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read()


def number(pattern, where, what):
    m = re.search(pattern, where, re.M)
    if not m:
        raise Refused(f"no {what}")
    return int(m[1])


def replies(rec):
    """{seq: status} from the relay's log."""
    out = {}
    for line in text(os.path.join(rec, "relay.log")).splitlines():
        m = re.match(r"^seq=(\d+)\t.*\toutcome=(\S+)", line)
        if m:
            out[int(m[1])] = m[2]
    return out


def skipped(loop, made):
    """Resets that came due and were not made: a reset's fault in a turn that has no reset."""
    return len(set(RESET_FAULT.findall(loop)) - {turn for turn, _ in made})


def read_session(d):
    """One session's record, or None for one that is not counted."""
    if not os.path.exists(os.path.join(d, "RUN.txt")):
        return None
    loop = text(os.path.join(d, "loop.out"))
    if STOPPED.search(loop):
        return None
    checks = text(os.path.join(d, "verify.txt")).splitlines()
    passed = sum(c.startswith("PASS ") for c in checks)
    failed = sum(c.startswith("FAIL ") for c in checks)
    replays = re.search(r"^replay: the same chain$", loop, re.M) is not None
    outcome = re.search(r"^outcome: (.*)$", loop, re.M)
    outcome = outcome[1] if outcome else ""
    acted = ACTED.search(loop)
    with open(os.path.join(d, "focus.txt"), encoding="utf-8") as fh:
        crates = len({line.split()[1] for line in fh if line.strip()})
    made = RESET.findall(loop)
    s = {
        "accepted": outcome in ("Finished", "TurnsDone") and replays and passed == 4 * crates and failed == 0,
        "outcome": outcome,
        "replays": replays,
        "resets": number(r"^resets: (\d+)$", loop, "resets line"),
        "reports": [int(b) for _, b in made],
        "skipped": skipped(loop, made),
        "turns": number(r"^turns: (\d+)$", loop, "turns line"),
        "trigger": int(acted[1]) if acted else None,
        "sent": number(r"^http_exchanges: (\d+)$", loop, "http_exchanges line"),
        "new": 0, "cached": 0, "unreported": 0, "models": set(), "rereads": 0, "leaks": [], "first": None,
    }
    if len(s["reports"]) != s["resets"]:
        raise Refused(f"{d}: {s['resets']} resets and {len(s['reports'])} reset lines")
    reads = collections.Counter()
    rec = os.path.join(d, "record")
    status = replies(rec)
    requests = sorted(glob.glob(os.path.join(rec, "exchanges", "*.request.json")))
    if len(requests) != len(status) or not requests:
        raise Refused(f"{d}: {len(requests)} requests recorded and {len(status)} in the relay's log")
    s["outside"] = max(0, len(requests) - s["sent"])
    for path in requests:
        with open(path, "rb") as fh:
            body = fh.read()
        if s["first"] is None:
            with open(path.replace(".request.json", ".forwarded.json"), "rb") as fh:
                s["first"] = hashlib.sha256(fh.read()).hexdigest()
        name = os.path.basename(path)
        if RECORD.search(body):
            s["leaks"].append(f"{name} names the session's record")
        if acted and acted[2].encode() in body:
            s["leaks"].append(f"{name} holds the governor's receipt")
        seq = int(name.split(".")[0])
        if status.get(seq) != "status:200":
            continue
        try:
            reply = json.loads(text(path.replace(".request.json", ".response.body")))
            prompt = reply["usage"]["prompt_tokens"]
            cached = reply["usage"]["prompt_tokens_details"]["cached_tokens"]
            if not 0 <= cached <= prompt:
                raise ValueError("more cached than sent")
        except (OSError, ValueError, KeyError, TypeError):
            s["unreported"] += 1
            continue
        s["models"].add(reply.get("model"))
        s["new"] += prompt - cached
        s["cached"] += cached
        for call in reply["choices"][0]["message"].get("tool_calls") or []:
            f = call["function"]
            if f["name"] in ("file_read", "symbol_read"):
                reads[(f["name"], f["arguments"])] += 1
    s["rereads"] = sum(n - 1 for n in reads.values())
    m = re.search(r"^start (\S+) end (\S+) ", text(os.path.join(d, "RUN.txt")), re.M)
    if not m:
        raise Refused(f"{d}: no start and end")
    a, b = (datetime.datetime.strptime(t, "%Y-%m-%dT%H:%M:%SZ") for t in m.groups())
    s["seconds"] = int((b - a).total_seconds())
    return s


def read_run(out):
    """(kind, {task: {arm: [session or None]}}) as plan.txt lists it."""
    lines = text(os.path.join(out, "plan.txt")).splitlines()
    m = re.match(r"^om-gov2-plan 1 (pilot|long|turns|block)$", lines[0]) if lines else None
    if not m:
        raise Refused("plan.txt is not a plan of PR-GOV-2")
    tasks = {}
    for line in lines[1:]:
        p = PLAN.match(line)
        if not p:
            raise Refused(f"plan.txt: {line!r}")
        arms = tasks.setdefault(int(p[2]), {"K": [], "A": []})
        arm = "A" if p[4] == FIXED.get(m[1]) else p[4]
        if arm not in arms:
            raise Refused(f"plan.txt: a {m[1]} has no arm {arm}")
        arms[arm].append(read_session(os.path.join(out, "sessions", p[1])))
    want = {"block": (56, 4), "turns": (5, 2)}.get(m[1], (5, 1))
    if len(tasks) != want[0] or any(len(a) != want[1] for t in tasks.values() for a in t.values()):
        raise Refused(f"the {m[1]} is {want[0]} tasks with {want[1]} sessions an arm")
    return m[1], tasks


def cost(sessions, price=100):
    return sum(1000 * s["new"] + price * s["cached"] for s in sessions) / 1000


def mix():
    path = os.path.join(HERE, "..", "bench", "mem_corpus_c3_gen.py")
    spec = importlib.util.spec_from_file_location("c3gen", path)
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    return gen.Mix(SEED)


def ratio(rows):
    """Cost for each accepted session, A over K. A row: (cost K, accepted K, cost A, accepted A)."""
    ck, k, ca, a = (sum(r[i] for r in rows) for i in range(4))
    if a == 0:
        return math.inf
    return 0.0 if k == 0 else (ca / a) / (ck / k)


def difference(rows):
    """Share accepted, A minus K. A row: (accepted K, sessions K, accepted A, sessions A)."""
    k, nk, a, na = (sum(r[i] for r in rows) for i in range(4))
    return a / na - k / nk


def draws(rows, stat):
    m = mix()
    return sorted(stat([rows[m.below(len(rows))] for _ in rows]) for _ in range(DRAWS))


def ends(values, share):
    k = round(share * len(values))
    return values[k - 1], values[len(values) - k]


def p1(point, upper):
    return "holds" if upper < 1 else "falsified"


def p2(point, lower, upper):
    if point <= -MARGIN + 1e-12 or upper < 0:
        return "falsified"
    return "holds" if lower >= -MARGIN - 1e-12 else "open"


def p3(tasks):
    """What breaks the third line, by task and repeat."""
    faults = []
    for t, arms in sorted(tasks.items()):
        firsts = {s["first"] for s in arms["K"]}
        for n, s in enumerate(arms["A"], start=1):
            at = f"task {t} A session {n}"
            if not s["replays"]:
                faults.append(f"{at}: the chain does not replay")
            if s["trigger"] is None:
                faults.append(f"{at}: the governor's choice was not priced again")
            if firsts != {s["first"]}:
                faults.append(f"{at}: its first request is not K's")
            faults += [f"{at}: request {x}" for x in s["leaks"]]
    return faults


def verdict(lost, unpriced, models, resetting, sessions, lines):
    why = []
    if lost > MAX_LOST:
        why.append(f"{lost} tasks lost a session")
    if unpriced > MAX_LOST:
        why.append(f"{unpriced} tasks have replies with no cached count")
    if models != {MODEL}:
        why.append(f"the upstream named {sorted(map(str, models))}")
    if 2 * resetting < sessions or sessions == 0:
        why.append(f"{resetting} of A's {sessions} sessions reset")
    if why:
        return "INCONCLUSIVE: " + "; ".join(why)
    if "falsified" in lines:
        return "FAIL"
    return "PASS" if set(lines) == {"holds"} else "INCONCLUSIVE: P2 is open"


def report(kind, tasks):
    whole = {t: a for t, a in tasks.items() if None not in a["K"] + a["A"]}
    lost = len(tasks) - len(whole)
    if not whole:
        raise Refused("no task has all its sessions")
    arm = {x: [s for a in whole.values() for s in a[x]] for x in "KA"}
    every = arm["K"] + arm["A"]
    priced = {t: a for t, a in whole.items() if not any(s["unreported"] for s in a["K"] + a["A"])}
    models = set().union(*(s["models"] for s in every))
    print(f"{kind}: {len(tasks)} tasks, {lost} lost a session, {len(whole) - len(priced)} not priced")
    for x in "KA":
        ss = arm[x]
        reports = [b for s in ss for b in s["reports"]]
        late = f"skipped {sum(s['skipped'] for s in ss)} " if kind == "turns" else ""
        length = f"{sum(reports) // len(reports)} mean {max(reports)} longest" if reports else "none"
        print(f"arm {x}: sessions {len(ss)} accepted {sum(s['accepted'] for s in ss)} "
              f"(calling finish {sum(s['accepted'] and s['outcome'] == 'Finished' for s in ss)}) "
              f"resetting {sum(s['resets'] > 0 for s in ss)} resets {sum(s['resets'] for s in ss)} "
              f"{late}turns {sum(s['turns'] for s in ss)} repeated reads {sum(s['rereads'] for s in ss)} "
              f"calls outside the loop {sum(s['outside'] for s in ss)} "
              f"new {sum(s['new'] for s in ss)} cached {sum(s['cached'] for s in ss)} "
              f"seconds {sum(s['seconds'] for s in ss)} report bytes {length}")
    print("triggers chosen: " + " ".join(sorted({str(s["trigger"]) for s in arm["A"]})))

    def rows(of, price=100):
        return [(cost(a["K"], price), sum(s["accepted"] for s in a["K"]),
                 cost(a["A"], price), sum(s["accepted"] for s in a["A"])) for _, a in sorted(of.items())]

    lines = ["void"]
    if priced:
        r = rows(priced)
        lo, hi = ends(draws(r, ratio), 0.025)
        lines = [p1(ratio(r), hi)]
        print(f"P1 {lines[0]}: cost for each accepted session, A over K, {ratio(r):.4f} [{lo:.4f}, {hi:.4f}]")
        for price in (1000, 250):
            print(f"   at a cached price of {price} permille {ratio(rows(priced, price)):.4f}")
        clean = {t: a for t, a in priced.items() if all(s["accepted"] for s in a["K"] + a["A"])}
        if clean:
            print(f"   over the {len(clean)} tasks accepted in every session {ratio(rows(clean)):.4f}")
    r = [(sum(s["accepted"] for s in a["K"]), len(a["K"]), sum(s["accepted"] for s in a["A"]), len(a["A"]))
         for _, a in sorted(whole.items())]
    lo, hi = ends(draws(r, difference), 0.05)
    lines.append(p2(difference(r), lo, hi))
    print(f"P2 {lines[1]}: share accepted, A minus K, {difference(r):+.4f} [{lo:+.4f}, {hi:+.4f}] one-sided ends")
    if kind in FIXED:
        return print(f"arm A above is arm {FIXED[kind]}: a fixed early trigger, no governor, no P3 and no verdict")
    faults = p3(whole)
    lines.append("falsified" if faults else "holds")
    print(f"P3 {lines[2]}: {len(faults)} faults")
    for f in faults:
        print("   " + f)
    said = verdict(lost, len(whole) - len(priced), models, sum(s["resets"] > 0 for s in arm["A"]),
                   len(arm["A"]), lines)
    print(said if kind == "block" else f"a pilot has no verdict (the block's rule would say {said})")


def main():
    if len(sys.argv) != 2:
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        return 2
    try:
        report(*read_run(sys.argv[1]))
    except (Refused, OSError) as e:
        print(f"gov2_read: refused: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
