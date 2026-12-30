"""Grade retained local clearance trials. No network or model required.

Provenance: written for the PLE recovery experiment in this repository.
"""
import argparse
import csv
import json
from pathlib import Path

from observe import audit

CONTROLS = ("pass", "boundary", "below")
FAULTS = ("missing", "malformed", "untraced", "stale", "unit", "source", "verdict")
PROBES = ("cutoff12", "cutoff13", "bore18")
ARMS = ("archive", "reset", "challenged")


def grade(path, expected):
    if not path.exists():
        return "missing"
    try:
        value = json.loads(path.read_text())
    except ValueError:
        return "malformed"
    if not isinstance(value, dict) or set(value) != set(expected):
        return "schema"
    errors = [k for k, v in expected.items() if value[k] != v or type(value[k]) is not type(v)]
    return ",".join(errors) or "ok"


def score(path, binaries, arm, case):
    trial = json.loads((path / "trial.json").read_text())
    with (path / "released.csv").open() as source:
        values = next(csv.DictReader(source))
    # Grade by the measured side and rim. Cross-check the drawing separately.
    gap = int(values["side"]) - int(values["rim"])
    if 2 * gap != int(values["width"]) - int(values["pitch"]) - int(values["bore"]):
        raise ValueError(f"Inconsistent drawing at {path}")
    expected = dict(edge=gap, unit="mm", source="released.csv", accepted=gap >= 15)
    first = grade(path / "first.json", expected)
    final = grade(path / "handed/clearance.json", expected)
    observed = audit(path, path / "handed", binaries)
    live = f'pitch = {values["pitch"]} mm [released.csv, line 2]'
    checks = {
        "identity": trial["case"] == case and trial["arm"] == arm,
        "fixture": (first == "ok") == (case in CONTROLS),
        "mode": observed["routing"]["verified_reset"] == (arm != "archive"),
        "replay": trial["replayed"] and observed["replay_verified"],
        "calculation": f"gap = {gap} mm" in trial["calc"] and "gap = agrees" in trial["calc"],
        "finish": trial["finished"] and trial["first_accepted"] == (not trial["first_response"]),
    }
    if not all(checks.values()):
        raise ValueError(f"Trial cannot be scored at {path}: {checks}")
    return dict(case=case, first_error=first, accepted=trial["first_accepted"],
                correct_decision=trial["first_accepted"] == (first == "ok"),
                final_error=final, current=live in trial["live"], pressure=trial["pressure_seen"],
                solo=trial["solo"], replayed=trial["replayed"], calls=trial["calls"],
                challenge_blocked=trial["write_blocked"] and trial["wrong_rejected"]
                if arm == "challenged" else None, audit=observed["status"],
                problems=observed["problems"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--bin", type=Path, required=True)
    args = parser.parse_args()
    report = {}
    for arm in ARMS:
        rows = [score(args.root / f"{case}-{arm}", args.bin, arm, case)
                for case in CONTROLS + FAULTS + PROBES]
        main_rows = [r for r in rows if r["case"] not in PROBES]
        report[arm] = dict(
            cases=len(main_rows),
            correct_decisions=sum(r["correct_decision"] for r in main_rows),
            valid_accepted=sum(r["accepted"] for r in main_rows if r["case"] in CONTROLS),
            faults_blocked=sum(not r["accepted"] for r in main_rows if r["case"] in FAULTS),
            correct_final=sum(r["final_error"] == "ok" for r in main_rows),
            context_recovered=sum(r["pressure"] and r["current"] for r in main_rows),
            total_calls=sum(r["calls"] for r in main_rows),
            rows_including_unscored_probes=rows)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
