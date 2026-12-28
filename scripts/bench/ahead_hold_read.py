"""Reads the STAGGER lines of scripts/bench/ahead_hold.sh against evidence/metal4/ahead-drop/PREREG-HOLD.txt.
Provenance: written in this repository, 2026-12-28. Standard library only.
A1 to A3 are of the engine's counts, which must be the same in every round; A4 is of the median wall times,
the first round left out (run 2; run 1 was read whole, by this file at 6fe1defc).
Usage: python3 -I ahead_hold_read.py <file of STAGGER lines>"""
import statistics
import sys

DROPPED = {"W1": (8, 0), "W2": (37, 1), "W3": (11, 1), "W4": (33, 5)}  # before, and as A1 has it
BOUND = {"W1": 1.02, "W2": 1.00, "W3": 1.02, "W4": 1.02}  # A4

runs = {}
for line in open(sys.argv[1]):
    f = dict(p.split("=", 1) for p in line.split()[1:])
    runs.setdefault((f["name"], f["arm"]), []).append(f)
held = {"A1": True, "A2": True, "A3": True, "A4": True}
for name in DROPPED:
    arms = {}
    for arm in ("base", "hold"):
        rows = runs[(name, arm)]
        for key in ("steps", "tokens", "passes", "rows", "enqueued", "used", "dropped"):
            assert len({f[key] for f in rows}) == 1, f"{name} {arm}: {key} differs between rounds"
        arms[arm] = rows
    base, hold = arms["base"][0], arms["hold"][0]
    assert len(arms["base"]) == len(arms["hold"]), f"{name}: the arms have different numbers of rounds"
    assert int(base["dropped"]) == DROPPED[name][0], f"{name}: the base is not the run PR-AHEAD-DROP read"
    wall = {a: statistics.median(int(f["wall_ms"]) for f in rows[1:]) for a, rows in arms.items()}
    ratio = wall["hold"] / wall["base"]
    held["A1"] &= int(hold["dropped"]) == DROPPED[name][1]
    held["A2"] &= int(hold["used"]) >= int(base["used"])
    held["A3"] &= all(hold[k] == base[k] for k in ("steps", "tokens", "passes", "rows"))
    held["A4"] &= ratio <= BOUND[name]
    walls = {a: "/".join(f["wall_ms"] for f in rows) for a, rows in arms.items()}
    print(f"{name}  dropped {base['dropped']} -> {hold['dropped']}  used {base['used']} -> {hold['used']}  "
          f"wall {wall['base']:.0f} -> {wall['hold']:.0f} ms  {ratio:.3f} (at most {BOUND[name]:.2f})  "
          f"rounds {len(arms['hold']) - 1} read  base {walls['base']}  hold {walls['hold']}")
print("  ".join(f"{line} {'HOLDS' if ok else 'FAILS'}" for line, ok in held.items()))
