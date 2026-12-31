"""Known answers, random structures and cases that must not pass.
Provenance: written here for the om-ple scenario bench, 2026-12-31.
"""
import csv
import json
import math
import random
import time

import bench
import cases
import frame


def values(c):
    c = bench.load(json.dumps(dict(c, limits=c["limits"] or [dict(id="x", quantity="s.x", most="0")])))
    for _, _, a, _ in bench.one(c, {}, set(), None):
        return a


def chance(rnd):
    """A random braced frame, and the same with every member cut in two."""
    n = rnd.randint(3, 6)
    nodes = {i: (i * 3 + rnd.uniform(-1, 1), rnd.uniform(-2, 4)) for i in range(n)}
    pairs = [(i, i + 1) for i in range(n - 1)] + [(i, i + 2) for i in range(n - 2) if rnd.random() < 0.5]
    members, loads, cut_nodes, cut_members, cut_loads = {}, [], dict(nodes), {}, []
    for j, (a, b) in enumerate(pairs):
        m = dict(E=rnd.uniform(5e10, 2e11), A=rnd.uniform(1e-3, 2e-2), I=rnd.uniform(1e-6, 1e-3), alpha=1.2e-5, hinge=[])
        if j >= n - 1 and rnd.random() < 0.5:
            m["hinge"] = [rnd.choice(("start", "end"))]
        p = dict(case="D", wx=rnd.uniform(-5e3, 5e3), wy=rnd.uniform(-2e4, 2e4), dT=rnd.uniform(-30, 30))
        members[j] = dict(m, ends=(a, b))
        loads.append(dict(p, member=j))
        mid = f"mid{j}"
        cut_nodes[mid] = tuple((x + y) / 2 for x, y in zip(nodes[a], nodes[b]))
        for half, ends, hinge in (("a", (a, mid), "start"), ("b", (mid, b), "end")):
            cut_members[f"{j}{half}"] = dict(m, ends=ends, hinge=[h for h in m["hinge"] if h == hinge])
            cut_loads.append(dict(p, member=f"{j}{half}"))
    point = dict(case="D", node=rnd.randrange(n), fx=rnd.uniform(-5e4, 5e4), fy=rnd.uniform(-5e4, 5e4), m=rnd.uniform(-2e4, 2e4))
    supports = {0: ["x", "y"] + ["turn"] * (rnd.random() < 0.5), n - 1: ["y"] + ["x"] * (rnd.random() < 0.5)}
    return (dict(nodes=nodes, members=members, supports=supports, loads=loads + [point]),
            dict(nodes=cut_nodes, members=cut_members, supports=supports, loads=cut_loads + [point]))


def run(out, assess, write, quiet=False):
    start, rows = time.monotonic(), []

    def row(group, name, want, got, faults, seconds=0.0):
        rows.append(dict(group=group, case=name, expected=want, observed=got, as_expected=not faults, seconds=round(seconds, 3), faults="; ".join(faults)))
        if faults and not quiet:
            print("BAD ", group, name, faults, flush=True)
    for name, c, want, near in cases.answers():
        t, faults = time.monotonic(), []
        a = values(c)
        for q, v in want.items():
            seen = a["values"].get(q, (math.nan,))[0]
            if not abs(seen / v - 1) <= near:
                faults.append(f"{q} is {seen}, by hand {v}")
        faults += [f"not proved: {w} {off}" for w, off, most in a["proofs"] if not off <= most] + ([str(a["fault"])] if a["fault"] else [])
        row("known answer", name, "agrees", "agrees" if not faults else "differs", faults, time.monotonic() - t)
    rnd, t, faults, worst = random.Random(1), time.monotonic(), [], 0.0
    for i in range(200):
        whole, cut = (frame.run(s, lambda _: 1.0) for s in chance(rnd))
        for a in (whole, cut):
            if not a["proofs"] or any(not off <= most for _, off, most in a["proofs"]):
                faults.append(f"{i}: not proved")
        size = max(abs(v[0]) for q, v in whole["values"].items() if ".reaction_" in q)
        for q, v in whole["values"].items():
            if ".reaction_" in q:
                worst = max(worst, abs(v[0] - cut["values"][q][0]) / size)
    if worst > 1e-6:
        faults.append(f"reactions move by {worst} when members are cut in two")
    row("random frames", "200 frames, each also with its members cut in two", "agrees", "agrees" if not faults else "differs", faults[:3], time.monotonic() - t)
    for name, c, want, fails, reviews in cases.wrong():
        data = c if isinstance(c, bytes) else json.dumps(c).encode()
        r, again = assess(data), assess(data)
        faults = []
        if r["status"] != want:
            faults.append(f"{r['status']}, expected {want}")
        if r["reasons"] != fails or r["review_reasons"] != reviews:
            faults.append(f"reasons {r['reasons']} {r['review_reasons']}, expected {fails} {reviews}")
        if {**r, "seconds": 0} != {**again, "seconds": 0}:
            faults.append("the second run differs")
        row("verdict", name, want, r["status"], faults, r["seconds"])
        if out:
            safe = "".join(ch if ch.isalnum() else "-" for ch in name)
            (out / f"{safe}.json").write_bytes(data)
            write(out / f"{safe}.result.json", r)
    verdicts = [r for r in rows if r["group"] == "verdict"]
    bad = [r["case"] for r in rows if not r["as_expected"]]
    total = dict(cases=len(rows), false_accepts=sum(r["observed"] == "pass" != r["expected"] for r in verdicts),
                 false_rejects=sum(r["observed"] == "fail" and r["expected"] == "pass" for r in verdicts), unexpected=bad)
    if out:
        with (out / "coverage.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, rows[0])
            w.writeheader()
            w.writerows(rows)
        write(out / "result.json", dict(schema="ple-scenario-selftest/1", status="fail" if bad else "pass", **total, seconds=round(time.monotonic() - start, 1), rows=rows))
    if not quiet:
        print(f"{len(rows)} cases: {total['false_accepts']} false accepts, {total['false_rejects']} false rejects, {len(bad)} unexpected, {time.monotonic() - start:.0f} s")
    return 1 if bad else 0
