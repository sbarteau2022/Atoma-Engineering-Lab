"""Reads two arms of `step_inproc.sh gdn1` round by round (PR-GDN-M1, evidence/metal4/gdn-m1/PREREG-1.txt).
Provenance: written in this repository, 2026-12-29. A run's step is the median gap between tokens after the 32nd; a round's
number is the second arm's step over the first's; the answer is the median round. The first arm is readable when the middle
five of its runs are within 10 %. Usage: python3 -I rows_pairs_read.py <out dir> <first arm> <second arm>"""
import json
import pathlib
import statistics
import sys

out, first, second = pathlib.Path(sys.argv[1]), *sys.argv[2:4]


def step(path):
    (r,) = [json.loads(line) for line in path.open()]
    return statistics.median((b - a) / 1e6 for a, b in zip(r["chunk_ns"][32:], r["chunk_ns"][33:]))


rounds = range(1, len(list(out.glob(f"{first}-r*.jsonl"))) + 1)
assert len(rounds) == 9, f"nine rounds are read, {len(rounds)} are here"
pairs = [(step(out / f"{first}-r{r}.jsonl"), step(out / f"{second}-r{r}.jsonl")) for r in rounds]
middle = sorted(a for a, _ in pairs)[2:7]
print("rounds:", " ".join(f"{b / a:.3f}" for a, b in pairs))
print(f"{second} over {first}, the median round: {statistics.median(b / a for a, b in pairs):.3f}")
print(f"middle five runs of {first}: {middle[0]:.2f} to {middle[-1]:.2f} ms, "
      f"{'readable' if middle[-1] <= 1.10 * middle[0] else 'UNREAD: over 10 % apart'}")
