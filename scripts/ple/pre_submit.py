"""Offline engineering review of a trusted case and/or a STEP/STL delivery.
Provenance: written here for PLE rehearsals, 2026-12-31.
"""
import argparse
import hashlib
import json
import os
import stat
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
EXIT = {"pass": 0, "fail": 1, "review": 3}


def digest(path):
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > 64 * 2**20:
            raise ValueError("expected a bounded regular file")
        return hashlib.file_digest(source, "sha256").hexdigest()


def check(name, files, out):
    """Use separate interpreters. A crash, incomplete report or stale input cannot pass."""
    command = [sys.executable, "-I", "-B", str(ROOT / name / "run.py"), "--out", str(out)]
    for key, path in files.items():
        command.extend(["--" + key, str(path)])
    try:
        done = subprocess.run(command, capture_output=True, timeout=160)
        report = out / "result.json"
        result = json.loads(report.read_bytes())
        status = result["status"]
        if done.returncode != EXIT[status]:
            raise ValueError("exit code and result disagree")
        hashes = ({"case": result["sha256"]} if name == "scenarios"
                  else {k: v["sha256"] for k, v in result["inputs"].items()})
        if status == "pass" and (not result["checks"] or any(
                row["status"] != "pass" for row in result["checks"])
                or set(hashes) != set(files)):
            raise ValueError("unverified checks or changed inputs")
        return dict(status=status, inputs=hashes, report_sha256=digest(report),
                    reasons=result["reasons"] + result["review_reasons"])
    except (OSError, subprocess.TimeoutExpired, ValueError, KeyError, TypeError, AttributeError) as exc:
        return dict(status="review", reasons=[str(exc)[:300]])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("case", "drawing", "step", "stl"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    cad = dict(drawing=a.drawing, step=a.step, stl=a.stl)
    if not all(cad.values()) and (any(cad.values()) or not a.case):
        p.error("provide --case or all three CAD inputs or both")
    out = a.out.resolve()
    if any((parent / ".git").exists() for parent in out.parents):
        p.error("choose a new output directory outside git")
    out.mkdir()
    reports = {}
    if a.case:
        reports["scenarios"] = check("scenarios", dict(case=a.case), out / "scenarios")
    if a.drawing:
        reports["cad_audit"] = check("cad_audit", cad, out / "cad_audit")
    # Check every input again after the last solver finishes. In particular,
    # a scenario may have changed while the geometry kernel was running.
    for report in reports.values():
        if report["status"] == "pass":
            try:
                if any(digest(getattr(a, k)) != h for k, h in report["inputs"].items()):
                    raise ValueError("input changed during review")
            except (OSError, ValueError) as exc:
                report.update(status="review", reasons=[str(exc)[:300]])
    statuses = {r["status"] for r in reports.values()}
    status = "fail" if "fail" in statuses else "review" if "review" in statuses else "pass"
    result = dict(status=status, reports=reports)
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    return EXIT[status]


if __name__ == "__main__":
    sys.exit(main())
