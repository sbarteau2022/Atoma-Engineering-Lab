"""Reads the STAGGER lines of scripts/bench/ahead_drop.sh (PR-AHEAD-DROP, evidence/metal4/ahead-drop/PREREG.txt).
Provenance: written in this repository, 2026-12-28. Standard library only.
For each workload: the engine's counts with the step ahead on (they must be the same in every round), the share of
the rows enqueued ahead that were dropped, and the median wall time with the step ahead on over that with it off.
Usage: python3 -I ahead_drop_read.py <file of STAGGER lines>"""
import statistics
import sys

runs = {}
for line in open(sys.argv[1]):
    f = dict(p.split("=", 1) for p in line.split()[1:])
    runs.setdefault((f["name"], f["overlap"]), []).append(f)
for name in sorted({n for n, _ in runs}):
    on, off = runs[(name, "1")], runs[(name, "0")]
    counts = {(f["steps"], f["tokens"], f["passes"], f["rows"], f["enqueued"], f["used"], f["dropped"]) for f in on}
    assert len(counts) == 1, f"{name}: the counts differ between rounds: {counts}"
    assert all(f["enqueued"] == "0" and f["tokens"] == on[0]["tokens"] for f in off), f"{name}: the arm without a step ahead"
    f = on[0]
    enq, used, drop = int(f["enqueued"]), int(f["used"]), int(f["dropped"])
    assert enq == used + drop, f"{name}: enqueued {enq} is not used {used} + dropped {drop}"
    t_on = statistics.median(int(r["wall_ms"]) for r in on)
    t_off = statistics.median(int(r["wall_ms"]) for r in off)
    print(f"{name}  gap {f['gap']:>2}  new {f['new']:>3}  cancel {f['cancel']:>2}  steps {f['steps']:>4}  tokens {f['tokens']:>4}  "
          f"passes {f['passes']:>4} of {f['rows']:>4} rows  enqueued {enq:>4}  used {used:>4}  dropped {drop:>4}  "
          f"share {drop / enq if enq else 0:.3f}  wall on {t_on:.0f} ms  off {t_off:.0f} ms  on/off {t_on / t_off:.3f}  "
          f"rounds {len(on)}")
