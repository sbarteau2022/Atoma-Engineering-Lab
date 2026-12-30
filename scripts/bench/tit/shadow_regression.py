# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
"""Recheck passing alternatives with only the new regression cases added."""

import subprocess
import sys
from pathlib import Path

from repair_tasks import ROOT
from shadow_lab import build, execute
from shadow_memory import read
from shadow_replay import flag, save

PATCH = "884aa18efbeb0afdcd3fc00487fd5555c7f40e81690141fd7b99b9c5b9a45010"
TESTS = {
    "om-fixed": ["cordic::tests::ln_normalizes_a_positive_fraction_below_one"],
    "om-regulator": [
        "epistemic::tests::zero_predictive_variance_gives_zero_gain_for_a_nonempty_draft",
        "holding::zero_cap_refuses_an_empty_draft_without_changing_the_governor",
        "ir::regulator::tests::a_policy_round_trips_and_refuses_what_it_states",
    ],
}


def main(root):
    patch = subprocess.check_output(
        ["git", "diff", PATCH + "^^", PATCH, "--", "crates"], cwd=ROOT
    )
    tasks = read(root, "tasks")
    baseline = read(root, "baseline")
    results = []
    if root.resolve() == ROOT or not (root / "repo" / "crates").is_dir():
        raise ValueError("need temporary study directory")

    def apply(*flags):
        subprocess.run(
            ["git", "apply", *flags], cwd=root / "repo", input=patch, check=True
        )

    apply()
    try:
        for crate, new in TESTS.items():
            binary = build(root, crate)
            expected = sorted(
                [tuple(p) for p in baseline[crate]]
                + [(n, False) for n in new if [n, False] not in baseline[crate]]
            )
            for r in read(root, "challenges"):
                if not r["green"] or tasks[r["id"]]["crate"] != crate:
                    continue
                key = flag(r["id"], r["plan"])
                status, names, _ = execute(root, binary, key, subset=new)
                if status not in ("passed", "failed") or names != sorted(
                    (n, False) for n in new
                ):
                    raise ValueError("unexpected test result")
                if r["exact"] and status != "passed":
                    raise ValueError("lost reference")
                results.append(
                    {
                        "id": r["id"],
                        "plan": r["plan"],
                        "exact": r["exact"],
                        "green": status == "passed",
                    }
                )
            status, names, _ = execute(root, binary)
            if status != "passed" or names != expected:
                raise ValueError("baseline drift")
    finally:
        apply("--reverse")
    save(root, "regression", results)
    print(
        len(results),
        "previously passing plans,",
        sum(not r["green"] for r in results),
        "rejected",
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
