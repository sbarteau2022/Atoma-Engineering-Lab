#!/usr/bin/env python3
"""Where the receipt writer's hand-over falls in a wave: the step that carries the prompts, and the one-token steps after it.

A saving on the later steps that comes back on the first is moved, not saved, so both are read and summed (issue 348).

    python3 -IB scripts/bench/writer_waves.py traces/

Provenance: written in this repository.
"""
import pathlib
import re
import statistics
import sys


def waves(path):
    """Hand-over in ms of each timed wave: (its first step, the rest of it)."""
    found = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("STEP "):
            s = dict(x.split("=", 1) for x in line.split()[1:])
            found.setdefault(s["wave"], []).append(int(s["handoff_ns"]) / 1e6)
    return [(w[0], sum(w[1:])) for w in found.values()]


def main():
    cells = {}
    for path in sorted(pathlib.Path(sys.argv[1]).rglob("b*-w*-p*-*.txt")):
        bits, width, arm = re.fullmatch(r"b(\d)-w(\d)-p\d+-(\w+)", path.stem).groups()
        cells.setdefault((bits, width, arm), []).extend(waves(path))
    print("mean ms a wave: bits width arm waves first-step later-steps both")
    for (bits, width, arm), all_waves in sorted(cells.items()):
        first, rest = (statistics.mean(x) for x in zip(*all_waves))
        print(f"{bits} {width} {arm:9} {len(all_waves)} {first:.3f} {rest:.3f} {first + rest:.3f}")


if __name__ == "__main__":
    main()
