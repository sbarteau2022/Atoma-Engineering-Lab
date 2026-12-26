"""Reads a rows probe pair (old kernel, new kernel) by the lines of evidence/metal4/rows-cloud/PREREG.txt.

Provenance: written in this repository for PR-ROWS-2 (ONE_MIND.md, R-042), 2026-12-26.
Run: python3 -I scripts/verify/rows_flat_read.py <old rows_probe.csv> <new rows_probe.csv>
Exit 1 when an output check failed, a cell is missing, or a line that ends the fix is crossed.
"""
import csv
import statistics
import sys

LAUNCHES = {"gate_up": 48, "down": 24, "q_proj": 6, "kv_proj": 12, "o_proj": 6, "head": 1}


def read(path):
    cells = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["check"] != "pass":
                sys.exit(f"{path}: {row['shape']} bits {row['bits']} rows {row['rows']}: check {row['check']}")
            cells[row["bits"], row["shape"], int(row["rows"])] = row
    return cells


def times(cells, bits, rows):
    """T(rows) in microseconds, and the same sum over each of the two passes."""
    got = [(n, cells[bits, shape, rows]) for shape, n in LAUNCHES.items()]
    passes = [[float(v) for v in row["pass_medians_us"].split(";")] for _, row in got]
    return sum(n * float(row["median_us"]) for n, row in got), [
        sum(n * p[i] for (n, _), p in zip(got, passes)) for i in range(len(passes[0]))]


def spills(cells, bits):
    """Rows of any shape whose machine code stores to the stack; None when the code was not read."""
    found = [(r, row["stack_store"]) for (b, _, r), row in cells.items() if b == bits]
    if not all(s.isdigit() for _, s in found):
        return None
    return sorted({r for r, s in found if int(s) > 0})


def main():
    old, new = read(sys.argv[1]), read(sys.argv[2])
    ended, control = [], []
    for bits in ("8", "4"):
        print(f"{bits}-bit, T in ms (the two passes)")
        t = {}
        for name, cells in (("old", old), ("new", new)):
            top = max(r for b, _, r in cells if b == bits)
            t[name] = {r: times(cells, bits, r)[0] for r in range(1, top + 1)}
            for r in t[name]:
                both = "  ".join(f"{p / 1000:8.2f}" for p in times(cells, bits, r)[1])
                print(f"  {name} {r:3d} rows {t[name][r] / 1000:8.2f}   ({both})   {t[name][r] / r / 1000:7.2f} a row")
        control.append(t["old"][8] / t["old"][4])
        flat = t["new"][8] / t["new"][4]
        steps = {r: t["new"][r] - t["new"][r - 1] for r in range(2, 17)}
        middle = statistics.median(steps.values())
        over = [r for r, d in steps.items() if d > 2 * middle]
        small = [round(t["new"][r] / t["old"][r], 3) for r in range(1, 5)]
        print(f"  CONTROL old T(8)/T(4) = {control[-1]:.2f}")
        print(f"  FLAT    new T(8)/T(4) = {flat:.2f}: {'holds' if flat <= 2 else 'KILLED' if flat > 3 else 'not met'}")
        print(f"  STEPS   median {middle / 1000:.2f} ms, over twice that at rows {over or 'none'}")
        print(f"  SMALL   new/old at 1 to 4 rows {small}: {'holds' if max(small) <= 1.05 else 'not met'}")
        code_old, code_new = spills(old, bits), spills(new, bits)
        print(f"  CODE    rows with stack_store: old {code_old}, new {code_new}")
        if flat > 3:
            ended.append(f"{bits}-bit FLAT")
        if code_new:
            ended.append(f"{bits}-bit CODE")
    print(f"CONTROL {'holds' if max(control) >= 3 else 'does not hold: the times here prove nothing about the fault'}")
    if ended:
        sys.exit("the fix does not hold: " + ", ".join(ended))


main()
