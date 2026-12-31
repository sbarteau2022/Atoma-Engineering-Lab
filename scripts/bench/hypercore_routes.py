"""Audit RT_PROFILE rows from one complete executor lifetime, in emission order.

Provenance: written in this repository for HyperCore. Only standard Python.
Usage: python3 -IB scripts/bench/hypercore_routes.py <stderr> [twins.csv] >routes.csv
Optional crossover input flags exact shape matches for follow-up only.
"""
import csv
from pathlib import Path
import runpy
import math
import sys

COUNTS = "qmv4 few4 qmv8 few8 exact library cuda".split()
CLOCKS = "encode_ms next_build_ms next_enqueue_ms wait_ms".split()


def shapes(text, width):
    if text == "-":
        return
    seen = set()
    for entry in text.split(","):
        bits, cols, out, route, count = entry.split(":")
        b, c, o, n = map(int, (bits, cols, out, count))
        shape = b, width, c, o
        if (b not in (4, 8) or c < 512 or c % 512 or o < 8 or o % 8 or n <= 0
                or route not in ("generic", "few") or shape in seen
                or max(c * o * b // 8, width * c, width * o) > 2**31 - 1):
            raise ValueError("invalid or duplicate Metal shape")
        seen.add(shape)
        yield shape, route, n


def parse(line):
    fields = {}
    for field in line.split()[1:]:
        name, value = field.split("=", 1)
        if name in fields:
            raise ValueError(f"duplicate field {name}")
        fields[name] = value
    ints = "rows_in_one_pass plan producer generation next_generation overlap ahead_hit".split()
    r = {k: int(fields[k]) for k in ints + COUNTS}
    if min(r.values()) < 0 or max(r.values()) >= 2**64 or max(r["overlap"], r["ahead_hit"]) > 1:
        raise ValueError("invalid id, count or flag")
    width = r["rows_in_one_pass"]
    if not 2 <= width <= 8 or not sum(r[k] for k in COUNTS):
        raise ValueError("invalid width or empty route")
    if (r["few4"] and width not in (2, 3, 4, 8)) or (r["few8"] and width != 8):
        raise ValueError("unavailable Metal twin")
    metal = sum(r[k] for k in COUNTS[:4])
    if sum(bool(n) for n in (metal, r["exact"], r["library"] + r["cuda"])) != 1:
        raise ValueError("conflicting backends")
    r["metal_shapes"] = fields["metal_shapes"]
    counts = dict.fromkeys(COUNTS[:4], 0)
    for (bits, _, _, _), route, n in shapes(r["metal_shapes"], width):
        counts[("few" if route == "few" else "qmv") + str(bits)] += n
    if any(counts[k] != r[k] for k in counts):
        raise ValueError("shape counts disagree with route")
    for k in CLOCKS:
        t = float(fields[k])
        if not math.isfinite(t) or t < 0:
            raise ValueError(f"invalid {k}")
        r[k] = t
    # Three independently rounded millisecond readings.
    if r["next_build_ms"] + r["next_enqueue_ms"] > r["encode_ms"] + 0.00151:
        raise ValueError("ahead work exceeds enclosing encode interval")
    if not r["overlap"] and (r["next_generation"] or r["next_build_ms"] or r["next_enqueue_ms"]):
        raise ValueError("unarmed pass recorded ahead work")
    return r


def audit(lines):
    result = []
    last = 0
    pending = None
    for number, line in enumerate(lines, 1):
        if not line.startswith("RT_PROFILE rows_in_one_pass="):
            continue
        try:
            r = parse(line)
            if r["ahead_hit"]:
                if pending is None or (r["generation"], r["producer"], r["rows_in_one_pass"]) != (
                        pending["next_generation"], pending["plan"], pending["rows_in_one_pass"]):
                    raise ValueError("ahead hit lacks a matching producer")
                pending["next_use"] = "claimed"
            else:
                if r["generation"] != last + 1 or r["plan"] != r["producer"]:
                    raise ValueError("missing, stale or foreign graph")
                last += 1
            if r["overlap"]:
                if r["next_generation"] != last + 1:
                    raise ValueError("nonconsecutive queued graph")
                last += 1
            r["next_use"] = "unclaimed" if r["overlap"] else "none"
            pending = r if r["overlap"] else None
            result.append(r)
        except (KeyError, ValueError) as e:
            raise ValueError(f"line {number}: {e}") from e
    if not result:
        raise ValueError("no multi-row profile")
    return result


def match_twins(rows, cells):
    # The microbenchmark says nothing about unmeasured shapes, switching
    # costs or device equivalence. Only identify candidates to remeasure.
    verdicts = {tuple(cell[:4]): cell[-1] for cell in cells}
    for r in rows:
        covered = probes = 0
        for shape, route, n in shapes(r["metal_shapes"], r["rows_in_one_pass"]):
            if route == "few" and shape in verdicts:
                covered += n
                if verdicts[shape] == "probe":
                    probes += n
        r["matched_few_products"] = covered
        r["probe_generic_products"] = probes


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    with open(sys.argv[1], encoding="utf-8") as stream:
        rows = audit(stream)
    if len(sys.argv) == 3:
        score = runpy.run_path(str(Path(__file__).with_name("hypercore_twins.py")))["score"]
        with open(sys.argv[2], encoding="utf-8", newline="") as f:
            match_twins(rows, score(f))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
