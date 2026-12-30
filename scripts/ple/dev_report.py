#!/usr/bin/env python3
"""Summarize eval/run.py results against the official dev roster without task text.

Use the kit's Python environment: python dev_report.py --kit PATH RUN/results.json
Reports missing measurements as zero in the full-set lower bound; an absent
task never contributes to a measured-only mean. Token counts are reported
usage, not bills (retries, judge and provider prices need separate accounting).

Provenance: written in this repository, 2026-12-30.
"""

import argparse
import json
from pathlib import Path
import sys


def summary(roster, data):
    rows = {}
    for row in data["tasks"]:
        name = row["id"]
        if name not in roster or name in rows:
            raise ValueError("unexpected or duplicate task")
        score = row["score"]
        if type(score) not in (int, float) or not 0 <= score <= 1:
            raise ValueError("invalid score")
        if type(row["measured"]) is not bool or (not row["measured"] and score):
            raise ValueError("invalid measurement flag or unmeasured score")
        rows[name] = row
    if not rows or len(roster) != 29:
        raise ValueError("expected a nonempty run and the 29-task PLE roster")
    missing = {k for k, r in rows.items() if not r["measured"]}
    if (data["complete"] is not (not missing) or set(data["unmeasured"]) != missing
            or abs(sum(r["score"] for r in rows.values()) / len(rows) - data["score"]) > 1.01e-6):
        raise ValueError("kit summary disagrees with task rows")
    result = [f'# Public PLE dev run for {data["submission"]}', '',
              f'Model `{data["model"]}` · Judge `{data["judge_model"]}` · {data["date"]}', '',
              '| Grading | Expected | Measured | Measured zero | Unmeasured | Absent | Measured mean | Full-set lower bound |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for group in [*sorted(set(roster.values())), "All"]:
        names = [k for k, v in roster.items() if group == "All" or group == v]
        scores = [rows[k]["score"] for k in names if k in rows and k not in missing]
        mean = f"{sum(scores)/len(scores):.6f}" if scores else "—"
        result.append(f"| {group} | {len(names)} | {len(scores)} | {scores.count(0)} | "
                      f"{len(missing.intersection(names))} | {len(set(names)-rows.keys())} | "
                      f"{mean} | {sum(scores)/len(names):.6f} |")
    if missing or len(rows) != len(roster):
        result += ["", "**Incomplete.** Missing measurements count as zero in the lower bound."]
    result += ["", "Reported tokens by trial. A dash means unavailable. Costs require provider records.",
               "", "| Roster # | Grading | Outcome | Score | Seconds | Input | Cache | Output |",
               "|---:|---|---|---:|---:|---:|---:|---:|"]
    for i, (name, group) in enumerate(roster.items(), 1):
        row = rows.get(name, {})
        state = row.get("kind", "absent")
        score = row["score"] if row.get("measured") else "—"
        usage = row.get("tokens") or {}
        seconds = row.get("seconds")
        result.append(f"| {i} | {group} | {state} | {score} | {seconds if seconds is not None else '—'} | "
                      + " | ".join(str(usage.get(k, "—")) for k in ("input", "cache", "output")) + " |")
    return "\n".join(result), not missing and len(rows) == len(roster)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", required=True, type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.kit.resolve()))
    from kit import artifacts

    roster = artifacts.load_dev_set(artifacts.DEV_SET_FILE)
    report, complete = summary({k: v.grading for k, v in roster.items()},
                               json.loads(args.results.read_text(encoding="utf-8")))
    print(report)
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
