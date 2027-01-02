"""Provenance: written here for the HyperCore overhead experiment. Run from the repo root."""
import csv
from hashlib import sha256
from math import comb, isfinite
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parents[2] / "evidence/hypercore/runtime"


def blocks(lines, processes):
    """One warmup quartet and eight measured ABBA quartets per process."""
    if len(lines) != processes * 36:
        raise ValueError("missing process or quartet")
    for i in range(0, len(lines), 4):
        group = []
        for j, arm in enumerate(["false", "true", "true", "false"]):
            run, block, enabled, count, elapsed, tail = lines[i+j].split()
            if (int(run), int(block), enabled, int(count)) != (i//36+1, i//4 % 9, arm, 780):
                raise ValueError("wrong process, workload or arm")
            if not 0 < int(tail) <= int(elapsed):
                raise ValueError("invalid clocks")
            group.append((int(elapsed), int(tail)))
        if i % 36:
            yield group


def summarize(label, values):
    n = len(values)
    k = max(i for i in range(n) if sum(comb(n, j) for j in range(i)) * 40 <= 2**n)
    ordered = sorted(values)
    print(label, "median % and sign interval", *(round(x, 3) for x in
          (median(values), ordered[k-1], ordered[-k])), "lower", sum(x < 0 for x in values), "/", n)


def compare(groups):
    for index, name in enumerate(["step time", "p99"]):
        ratios = []
        for group in groups:
            a, b, c, d = (r[index] for r in group)
            ratios.append(100 * ((b+c)/(a+d)-1))
        summarize(name, ratios)


# These are the CRLF digests printed in writer-m1 run 53260251973.
HOSTED = {
    4: "fd37947c198992b79e03246fd365803ee55e765468569fc2cda76bab5dac9673",
    8: "d128bd80eeaa9755aff07d4f866ebf3aecb2f0221c433df79862868e0b5c3276",
}


def paired_rows(rows, disk=False, *, prefill=False):
    arms = ("ram", "disk") if disk else ("disabled", "mirror")
    field = "mode" if disk else "observer"
    if prefill:
        arms, field = ("serial", "pipeline"), "prefill"
    if len(rows) != 8:
        raise ValueError("missing quartet")
    for i, row in enumerate(rows):
        if int(row["position"]) != i or row[field] != arms[int(i in (1, 2, 4, 7))]:
            raise ValueError("wrong order")
        if prefill and int(row["pipelined"]) != (28 if row[field] == "pipeline" else 0):
            raise ValueError("wrong issue count")
        if disk:
            n, seconds = int(row["requests"]), float(row["seconds"])
            if (n <= 0 or n % 4 or not isfinite(seconds) or seconds < 7
                    or abs(n * 8 / seconds - float(row["tokens_s"])) > 0.1
                    or not 0 < int(row["p50_us"]) <= int(row["p99_us"]) <= int(row["max_us"])):
                raise ValueError("invalid HTTP workload")
        elif ([int(row[k]) for k in ("prompt", "new", "enqueued", "used", "dropped")]
              != [64, 64, 2016, 1984, 32] or not 1 <= int(row["p99_step"]) <= 63):
            raise ValueError("invalid hosted workload")
    # Adjacent runs reverse order. Each pair below is control, candidate.
    return [(rows[i], rows[j]) for i, j in [(0, 1), (3, 2), (5, 4), (6, 7)]]


def report_pairs(label, pairs, names):
    for name in names:
        a, b = zip(*[(float(row[name]), float(other[name])) for row, other in pairs])
        if not all(isfinite(v) and v > 0 for v in (*a, *b)):
            raise ValueError("invalid timing")
        print(label, name, "mean change %, median paired change %, faster pairs",
              round(100 * (sum(b)/sum(a) - 1), 2),
              round(median(100 * (y/x - 1) for x, y in zip(a, b)), 2),
              sum(y > x if name == "tokens_s" else y < x for x, y in zip(a, b)), "/ 4")


STARTUP = ("ttft_ms", "tokens_s", "p99_gap_ms", "first_ms", "middle_ms", "last_ms", "interior_p99_ms")
COSTS = tuple(f"{stage}{step}_ms" for step in range(4) for stage in ("wait", "record", "journal"))


def prefill_verdict(rows):
    """Evaluate one precision independently. Four pairs can only qualify a follow-up."""
    pairs = paired_rows(rows, prefill=True)
    for row in rows:
        if any(not 0 < float(row[key]) < float("inf") for key in STARTUP):
            raise ValueError("missing timing")
        if any(not 0 <= float(row[key]) < float("inf") for key in COSTS):
            raise ValueError("invalid stage cost")
        if row["peak_bytes"] != "" and int(row["peak_bytes"]) <= 0:
            raise ValueError("invalid peak")
    ratios = {key: [float(b[key]) / float(a[key]) for a, b in pairs] for key in STARTUP}
    qualifies = (median(ratios["ttft_ms"]) <= 0.95 and sum(t < 1 for t in ratios["ttft_ms"]) >= 3
                 and median(ratios["tokens_s"]) >= 1 and median(ratios["p99_gap_ms"]) <= 1)
    return pairs, qualifies


def prefill_report(bits, data):
    rows = list(csv.DictReader(data.splitlines()))
    pairs, qualifies = prefill_verdict(rows)
    label = f"M1 {bits} prefill"
    report_pairs(label, pairs, STARTUP)
    for arm, group in zip(("serial", "pipeline"), zip(*pairs)):
        print(label, arm, "median across runs", *(f"{key}={median(float(r[key]) for r in group):.4f}"
                                                 for key in COSTS))
        print(label, arm, "peak bytes", *(r["peak_bytes"] or "unreported" for r in group),
              "p99 steps", *(r["p99_step"] for r in group))
    return qualifies


if __name__ == "__main__":
    for bits, digest in HOSTED.items():
        data = (DATA / f"fused-{bits}.csv").read_text()
        if sha256(data.replace("\n", "\r\n").encode()).hexdigest() != digest:
            raise ValueError("different hosted record")
        report_pairs(f"M1 {bits}", paired_rows(list(csv.DictReader(data.splitlines()))),
                     ("tokens_s", "ttft_ms", "middle_ms", "p99_gap_ms", "interior_p99_ms"))
    with (DATA / "http-worker.csv").open() as source:
        report_pairs("HTTP disk vs RAM", paired_rows(list(csv.DictReader(source)), disk=True),
                     ("tokens_s", "p50_us", "p99_us"))
    for name, runs in [("steps", 6), ("fusion", 12)]:
        groups = list(blocks((DATA / f"{name}.txt").read_text().splitlines(), runs))
        if name == "steps":
            print("mirror vs disabled, first build")
            compare(groups)
        else:
            order = "ABBA" + "BAAB" + "ABBA"
            print("mirror vs disabled, fused")
            compare([g for i, g in enumerate(groups) if order[i//8] == "B"])
            print("mirror vs disabled, original")
            compare([g for i, g in enumerate(groups) if order[i//8] == "A"])
            # Compare enabled arms across adjacent processes at equal positions.
            for index, metric in enumerate(["step time", "p99"]):
                ratios = []
                for i in range(0, runs, 2):
                    left, right = (i, i+1) if order[i] == "A" else (i+1, i)
                    for block in range(8):
                        old, new = [sum(r[index] for r in groups[p*8+block][1:3]) for p in (left, right)]
                        ratios.append(100 * (new/old-1))
                summarize("fused vs original " + metric, ratios)
