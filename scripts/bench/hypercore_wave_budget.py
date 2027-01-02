"""Read the 96 archived writer processes without extracting or rerunning them.
Provenance: written here for HyperCore. This is a sensitivity analysis only.
Run with python3 -IB scripts/bench/hypercore_wave_budget.py from the repo root.
"""
import csv
from pathlib import Path
import re
from statistics import median
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[2] / "evidence/hypercore/writer/m1"


def process(text, width):
    if width not in (4, 8):
        raise ValueError("unknown width")
    waves = [[] for _ in range(128 // width)]
    done = []
    prev = 0
    for line in text.splitlines():
        if not line.startswith(("STEP ", "DONE ")):
            continue
        fields = dict(x.split("=", 1) for x in line.split()[1:])
        if line.startswith("DONE "):
            done.append(fields)
            continue
        wave, at = int(fields["wave"]), int(fields["at_ns"])
        if (done or int(fields["tokens"]) != width or at <= prev or not 0 <= wave < len(waves)
                or wave and len(waves[wave - 1]) != 64 or len(waves[wave]) >= 64):
            raise ValueError("unexpected wave, incomplete width or clock regression")
        waves[wave].append(at)
        prev = at
    if len(done) != 1 or any(len(w) != 64 for w in waves):
        raise ValueError("missing wave or close")
    end = done[0]
    if [int(end[k]) for k in ("width", "waves", "completions", "tokens")] != [width, len(waves), 128, 8192]:
        raise ValueError("inconsistent workload")
    if int(end["receipts"]) != 8320 or any(
            not re.fullmatch("[a-f0-9]{64}", end[k]) for k in ("tokens_sha256", "receipts_sha256")):
        raise ValueError("unexpected receipt count or digest")
    wall = int(end["wall_ns"])
    if wall < prev:
        raise ValueError("clock ends before delivery")
    first, middle, last = [], [], []
    for w in waves:
        first.append(w[1] - w[0])
        last.append(w[-1] - w[-2])
        middle.extend(y - x for x, y in zip(w[1:-1], w[2:-1]))
    later = middle + last
    gaps = sorted(first + later)
    threshold = gaps[(len(gaps) - 1) * 99 // 100]
    tail = sum(x >= threshold for x in gaps)
    first_share = sum(x >= threshold for x in first) / tail
    endpoint_share = sum(x >= threshold for x in first + last) / tail
    middle_p99 = sorted(middle)[(len(middle) - 1) * 99 // 100]
    later_p99 = sorted(later)[(len(later) - 1) * 99 // 100]
    # Exclude wave zero only for this diagnostic, leaving the full ledger intact.
    repeats = sum(x > later_p99 for x in first[1:]) / (len(first) - 1)
    # Replace just the first interval with the average subsequent interval.
    # No clipping. Never also subtract writer time embedded in these gaps.
    excess = sum(first) - sum(later) / 62
    both_excess = sum(first + last) - 2 * sum(middle) / 61
    identity = (end["tokens_sha256"], end["receipts_sha256"], end["receipts"])
    return dict(wall=wall, first=median(first), middle=median(middle), last=median(last),
                first_share=first_share, endpoint_share=endpoint_share, p99=threshold,
                later_p99=later_p99, middle_p99=middle_p99, repeats=repeats,
                excess=excess, both_excess=both_excess, middle_total=sum(middle), identity=identity)


def load(root):
    data = {}
    for bits in (4, 8):
        with tarfile.open(root / f"traces-{bits}bit.tar.xz", "r:xz") as tar:
            for member in tar:
                match = re.fullmatch(r"b(\d)-w(\d)-p(\d+)-(base|candidate)\.txt", Path(member.name).name)
                if not match:
                    continue
                b, w, pair, arm = match.groups()
                key = int(b), int(w), int(pair), arm
                if key in data or int(b) != bits or int(w) not in (4, 8) or not member.isfile():
                    raise ValueError(f"unexpected trace {member.name}")
                data[key] = process(tar.extractfile(member).read().decode(), int(w))
    expected = {(b, w, i, a) for b in (4, 8) for w in (4, 8)
                for i in range(1, 13) for a in ("base", "candidate")}
    if set(data) != expected:
        raise ValueError("expected 96 processes")
    return data


def summarize(data):
    for bits in (4, 8):
        for width in (4, 8):
            pairs = [(data[bits, width, i, "base"], data[bits, width, i, "candidate"])
                     for i in range(1, 13)]
            if len({r["identity"] for pair in pairs for r in pair}) != 1:
                raise ValueError("different tokens or receipts within a cell")
            for idx, arm in enumerate(("base", "candidate")):
                metrics = []
                for pair in pairs:
                    base, r = pair[0], pair[idx]
                    modeled = r["wall"] - r["excess"]
                    both = r["wall"] - r["both_excess"]
                    metrics.append((
                        r["first"] / 1e6, r["middle"] / 1e6, r["last"] / 1e6,
                        100 * r["first_share"], 100 * r["endpoint_share"],
                        r["p99"] / 1e6, r["later_p99"] / 1e6, r["middle_p99"] / 1e6,
                        100 * r["repeats"], 100 * r["middle_total"] / r["wall"],
                        100 * (base["wall"] / r["wall"] - 1),
                        100 * (base["wall"] / modeled - 1),
                        100 * (base["wall"] / both - 1),
                        100 * (both - base["wall"] / 1.05) / r["middle_total"]))
                yield [bits, width, arm, *(round(median(col), 3) for col in zip(*metrics))]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow((
        "bits width arm first_ms middle_ms last_ms first_tail_pct endpoints_tail_pct "
        "p99_ms without_first_p99_ms middle_p99_ms repeat_first_above_later_p99_pct "
        "middle_wall_pct observed_gain_pct modeled_first_gain_pct modeled_both_gain_pct "
        "middle_cut_needed_pct").split())
    writer.writerows(summarize(load(ROOT)))
