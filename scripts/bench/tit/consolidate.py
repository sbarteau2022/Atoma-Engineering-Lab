# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
"""Consolidate only tested plans, retaining negative evidence per source crate."""

import argparse
import hashlib
import json
from pathlib import Path

from chamber import PIN, caught, passed_tests

ARMS = ("include", "module")


def summarize(row):
    # A failing crate cannot selectively credit a method merely because some
    # tests ran. Unreached helpers are unknown, not independently verified.
    detected = set(row.get("detected", []))
    groups = row["groups"]
    if not groups or not row["baseline"] or any(not v for v in groups.values()):
        raise ValueError("no baseline or no candidate")
    if not detected.issubset({p for names in groups.values() for p in names}):
        raise ValueError("unrecognized marker")
    clean = row["matched"] and row["baseline"] == row["passed"] and not row["warnings"]
    return sorted(
        sid for sid, paths in groups.items() if clean and set(paths) <= detected
    )


def learn(rows):
    unique = {}
    for row in rows:
        key = row["crate"], row["arm"]
        if key in unique or row["arm"] not in ARMS:
            raise ValueError("duplicate or unknown outcome")
        unique[key] = row
    crates = sorted({crate for crate, _ in unique})
    if any((crate, arm) not in unique for crate in crates for arm in ARMS):
        raise ValueError("unpaired trials")
    verified = {k: summarize(v) for k, v in unique.items()}

    # The same task universe for both arms, counting abstentions as zero
    # yield. Give each source crate one vote regardless of suite size.
    def yield_fraction(crate, arm):
        possible = set().union(*(unique[crate, a]["groups"] for a in ARMS))
        return len(verified[crate, arm]) / len(possible)

    def scores(sources):
        return {
            arm: (1 + sum(yield_fraction(c, arm) for c in sources)) / (2 + len(sources))
            for arm in ARMS
        }

    def choice(sources):
        strength = scores(sources)
        if strength["include"] == strength["module"]:
            return None
        return max(strength, key=strength.get)

    folds = []
    for held in crates:
        sources = [c for c in crates if c != held]
        winner = choice(sources)
        unstable = [
            c for c in sources if choice([i for i in sources if i != c]) != winner
        ]
        folds.append(
            {
                "held": held,
                "scores": scores(sources),
                "winner": winner,
                "unstable_when_removed": unstable,
                "verified": {a: verified[held, a] for a in ARMS},
            }
        )
    return {"pin": PIN, "folds": folds, "outcomes": [unique[k] for k in sorted(unique)]}


def audit(f, bins):
    # Reconstruct the score from the files, independent of cached runner totals.
    result = json.loads(f.read_text())
    crate = result["crate"]
    if (
        f.stem != crate + "-" + result["arm"]
        or hashlib.sha256(f.with_suffix(".patch").read_bytes()).hexdigest()
        != result["patch_digest"]
    ):
        raise ValueError("mismatched evidence")
    expected = passed_tests((f.parent / (crate + ".log")).read_text(), len(bins))
    if not expected:
        raise ValueError("missing successful baseline")
    log = f.with_suffix(".log").read_text()
    names = passed_tests(log, len(bins))
    result.update(
        baseline=len(expected),
        passed=len(names),
        matched=result["matched"] and expected == names,
        warnings=sum(line.startswith("warning:") for line in log.splitlines()),
    )
    detected = []
    if result["matched"]:
        mutant = f.with_suffix(".mutations").read_text()
        if "test result: FAILED." in mutant:
            for sid, paths in result["groups"].items():
                for i, p in enumerate(paths):
                    if caught(mutant, f"TIT_MUTANT_{sid}_{i}_END", p):
                        detected.append(p)
    result["detected"] = detected
    return result


def save(root):
    from refactor import inventory

    bins = inventory()
    rows = []
    repairs = []
    for f in sorted(root.glob("*.json")):
        if not f.stem.endswith(("-module", "-include", "-repair")):
            continue
        result = audit(f, bins[json.loads(f.read_text())["crate"]])
        if result["arm"] == "repair":
            repairs.append(result)
        else:
            rows.append(result)
    if not rows:
        raise ValueError("no paired evidence")
    report = learn(rows)
    report["followups"] = repairs
    report["missing_crates"] = sorted(set(bins) - {r["crate"] for r in rows})
    (root / "outcomes.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    save(parser.parse_args().root)
