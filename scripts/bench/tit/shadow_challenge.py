# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
"""Challenge retained memories with the entire two-comparison action space."""

import importlib.util
import sys
from pathlib import Path

from repair_tasks import ROOT
from shadow_lab import build, execute
from shadow_memory import consolidate, read
from shadow_replay import ALL, flag, save


def challenge_bank(root):
    state = consolidate(root)
    baselines = read(root, "baseline")
    rows = []
    for crate in sorted({m["crate"] for m in state["bank"]}):
        binary = build(root, crate)
        expected = list(map(tuple, baselines[crate]))
        for m in state["bank"]:
            if m["crate"] != crate:
                continue
            answer = tuple(m["answer"])
            for p in ALL:
                outcome, names, secs = execute(root, binary, flag(m["id"], p))
                if outcome not in ("passed", "failed") or expected != names:
                    raise ValueError((m["id"], p, outcome))
                if p == answer and outcome != "passed":
                    raise ValueError("lost reference")
                rows.append(
                    {
                        "id": m["id"],
                        "plan": p,
                        "exact": p == answer,
                        "green": outcome == "passed",
                        "seconds": secs,
                    }
                )
            print(m["id"], sum(r["green"] for r in rows[-36:]), flush=True)
            save(root, "challenges", rows)
    return rows


def sampler():
    spec = importlib.util.spec_from_file_location(
        "tit_role", ROOT / "scripts/verify/tit_role.py"
    )
    role = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(role)
    return role


def sampling(rows):
    role = sampler()
    stream = [r for r in rows if not r["exact"]]
    result = {}
    for rate in (4, 8, 16):
        for arm in role.ARMS1[:5]:
            counts = []
            costs = []
            for rep in range(32):
                keep = role.keeps(arm, len(stream), rate, rep)
                counts.append(
                    len(
                        {
                            r["id"]
                            for r, k in zip(stream, keep, strict=True)
                            if k and r["green"]
                        }
                    )
                )
                costs.append(int(keep.sum()))
            result[f"{arm}/{rate}"] = {
                "mean_probes": sum(costs) / 32,
                "mean_detected": sum(counts) / 32,
                "worst_detected": min(counts),
            }
    return result


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    rows = challenge_bank(root)
    save(root, "sampling", sampling(rows))
