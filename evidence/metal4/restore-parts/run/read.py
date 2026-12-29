"""Prints the tables of PR-RESTORE-PARTS from 8bit.txt and 4bit.txt beside it.
Provenance: written in this repository."""
import pathlib
import re
from collections import defaultdict
from statistics import median

GROUPS = {
    "scheduling": ["sched", "confirm", "room"],
    "saving others": ["out-read-state", "out-read-page", "out-store"],
    "taking back": ["back-store", "back-write"],
    "computing": ["submit", "wait"],
    "recording": ["record"],
}
here = pathlib.Path(__file__).parent
for width in ("8bit", "4bit"):
    rows = defaultdict(list)
    for line in (here / f"{width}.txt").read_text().splitlines():
        if line.startswith("PARTS ") and " round=0 " not in line:
            f = dict(re.findall(r"(\S+)=(\S+)", line))
            rows[int(f["length"]), f["arm"]].append(f)
    for length in (512, 1024, 2048):
        for arm in ("read256", "kept", "ssd", "ssd-idle"):
            r = rows[length, arm]
            ms = lambda f, name: float(f.get(name, "0/0").split("/")[0])
            col = lambda name: median(ms(f, name) for f in r)
            first = median(float(f["first_ms"]) for f in r)
            print(f"\n{width} {length} {arm}: rounds {len(r)}, first token {first:.0f} ms, "
                  f"saved before it {median(int(f['spilled_before_first']) for f in r):.0f}, "
                  f"backlog {median(int(f['unwritten']) for f in r) / 2**20:.0f} MiB")
            rest = [float(f["first_ms"]) - sum(ms(f, n) for g in GROUPS.values() for n in g) for f in r]
            for g, names in GROUPS.items():
                all_ = median(sum(ms(f, n) for n in names) for f in r)
                print(f"  {g:14} {all_:7.1f} ms {all_ / first:5.0%}  " + "  ".join(f"{n} {col(n):.1f}" for n in names))
            print(f"  {'not named':14} {median(rest):7.1f} ms {median(rest) / first:5.0%}")
            if arm.startswith("ssd"):
                less = median(float(f["first_ms"]) - sum(ms(f, n) for n in GROUPS["saving others"]) for f in r)
                print(f"  in out-store: out-wait {col('out-wait'):.1f}; in back-store: file {col('back-file'):.1f}, digest "
                      f"{col('back-digest'):.1f}; the writer's own: write {col('w-write'):.1f}, digest {col('w-digest'):.1f}; "
                      f"first token less saving others {less:.0f} ms (estimate)")
