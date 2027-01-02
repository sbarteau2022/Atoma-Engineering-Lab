"""Audit a trusted, retained om-ple task before closing a local run.

Read only. Requires om-ple and om-telemetry's run_times built from the same
checkout. Does not run model-generated commands. Provenance: written here
for PLE rehearsal, 2026-12-30.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def post_tool_cache(detail):
    """Count first requests after executed tools once per turn, excluding retries."""
    turns = {row["turn"] + 1 for row in detail["tool_call_rows"]
             if row["disposition"] == "ran" and row["tool"] not in ("finish", "recall")}
    calls = [call for call in detail["model_calls"]
             if call["turn"] in turns and call["attempt"] == 1]
    paired = [call for call in calls if type(call["cached"]) is int and type(call["input"]) is int]
    return dict(eligible=len(calls), reported=len(paired), absent=len(calls) - len(paired),
                hits=sum(call["cached"] > 0 for call in paired) if paired else None,
                cached_tokens=sum(call["cached"] for call in paired) if paired else None,
                input_tokens=sum(call["input"] for call in paired) if paired else None)


def timing_matches(row, call):
    """run_times represents an untimed readback as zero. Keep it distinct."""
    ms = int(row[4])
    if row[0] == "tool" and (int(row[2]), int(row[3])) != (call["turn"], call["index"]):
        return False
    took = call["took_ms"]
    if type(took) is int:
        return ms == took
    if (row[0] != "tool" or ms != 0 or not isinstance(took, dict)
            or not took.get("absent", "").startswith("the loop read its clock on one side")):
        return False
    # A reply cut off at its limit is refused before the clock is read.
    if row[5] == "reply_truncated":
        return call["ending"] == "refused_for_form" and call["disposition"] == "refused"
    if row[5] == "readback_due" or (row[5] == "readback_wrong" and call["tool"] == "restate"):
        return call["ending"] == "refused_by_rule" and call["disposition"] == "refused"
    return (row[5] == "" and call["tool"] == "restate" and call["ending"] == "passed"
            and call["disposition"] == "restated")


def audit(record, handed, binaries):
    receipt = load(record / "receipts/receipt.json")
    report = record / "receipts/report"
    task = load(report / "task.json")
    problems = []
    if not receipt["agents"] or task["head"] != receipt["head"]:
        raise ValueError("empty or mismatched record")
    sitrep = receipt.get("sitrep_sha256")
    if sitrep is not None:
        snapshot = (record / "receipts/SITREP.md").read_bytes()
        if hashlib.sha256(snapshot).hexdigest() != sitrep:
            problems.append("SITREP digest mismatch")
    for field in ("warnings", "rules_waived"):
        problems.extend(f"{field}: {msg}" for msg in receipt[field])
    if receipt["workbook"].get("without_a_second_route"):
        problems.append("unverified calculator lines")
    # Compare only local artifacts. Reject absolute paths outside the original
    # workdir before asking the Rust replayer to resolve its recorded paths.
    facts = load(record / "facts.json")
    root = Path(facts["workdir"])
    files = {}
    for line in facts["files"].splitlines():
        digest, path = line.split("  ", 1)
        relative = Path(path).relative_to(root)
        target = (handed / relative).resolve()
        if not target.is_relative_to(handed.resolve()):
            raise ValueError("artifact outside handed folder")
        with target.open("rb") as source:
            found = hashlib.file_digest(source, "sha256").hexdigest()
        if found != digest:
            problems.append(f"artifact changed: {relative}")
        files[str(relative)] = digest
    if len(files) != len(receipt["files"]):
        problems.append("incomplete file inventory")
    replay = subprocess.run([binaries / "om-ple", "replay", record, handed],
                            capture_output=True, text=True, timeout=180)
    if replay.returncode:
        problems.append("receipt or artifact replay failed")
    logs = {a["head"]: a["log"] for a in task["agents"]}
    agents = []
    for agent in receipt["agents"]:
        index = agent["record"]
        if not index.isdecimal():
            raise ValueError("invalid record number")
        path = (report / logs[agent["head"]]).resolve()
        if not path.is_relative_to(report.resolve()):
            raise ValueError("agent log outside report")
        detail = load(path)
        if not isinstance(detail["record"]["times"], str):
            problems.append("missing timing chain")
        result = subprocess.check_output([binaries / "examples/run_times", record / index],
                                         text=True, timeout=120)
        rows = [line.split("\t") for line in result.splitlines()]
        if any(row[0] == "failed" for row in rows):
            problems.append("failed model request")
        timings = {}
        for key, source in [("model","model_calls"), ("tool","tool_call_rows")]:
            selected = [row for row in rows if (row[0] == "tool") == (key == "tool")]
            calls = detail[source]
            if (len(selected) != agent[key+"_calls"] or len(selected) != len(calls)
                    or not all(timing_matches(row, call) for row, call in zip(selected, calls))):
                problems.append(f"{agent['agent']} {key} timing or count mismatch")
            millis = [int(row[4]) for row in selected]
            timings[key] = dict(count=len(millis), sum_ms=sum(millis), max_ms=max(millis, default=0),
                                untimed=sum(isinstance(c["took_ms"], dict) for c in calls))
        if agent["outcome"] != "finished":
            problems.append(f"{agent['agent']} ended {agent['outcome']}")
        for call in detail["tool_call_rows"]:
            if call["tool"] != "finish" and call["ending"] != "passed":
                problems.append(f"{agent['agent']} {call['tool']} ended {call['ending']}")
        agents.append(dict(agent=agent["agent"], tokens=agent["tokens"], timings=timings,
                           post_tool_cache=post_tool_cache(detail),
                           finish_refusals=detail["quality"]["finish_refused"], tools=detail["tool_calls"]))
    routing = {key: facts.get(key) for key in ("adaptive", "window", "subagents", "prompt_trigger",
                                              "engineering_started", "blind_check", "verified_reset")}
    return dict(routing=routing, status="review" if problems else "pass", problems=problems, agents=agents,
                receipt=receipt["head"], sitrep_sha256=sitrep, model=receipt["model"], artifacts=files,
                workbook=receipt["workbook"], replay_verified=replay.returncode == 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("handed", type=Path)
    parser.add_argument("--bin", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = audit(args.record, args.handed, args.bin)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, subprocess.SubprocessError) as exc:
        result = dict(status="error", problems=[str(exc)])
    print(json.dumps(result, indent=2))
    return int(result["status"] != "pass")


if __name__ == "__main__":
    sys.exit(main())
