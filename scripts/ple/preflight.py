#!/usr/bin/env python3
"""Offline review of a packed PLE commit using a trusted google-research/ple checkout.

Run with the kit's Python environment and --kit PATH. Uses the files stage of
kit/check.py (tested at 40357c96), without building or starting a model.
Incomplete coverage and provenance warnings block our release even when the
kit would accept them. This does not replace kit check or review the writeup.

Provenance: written in this repository, 2026-12-30.
"""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile


def issues(report):
    if not report["accepted"] or report["problems"]:
        yield "kit refused the export"
    tasks = report["tasks"]
    if len(tasks) != 29 or any(t["status"] != "ok" for t in tasks):
        yield "incomplete dev coverage"
    if report["warnings"] or any(t["warnings"] or t["problems"] for t in tasks):
        yield "inspect kit artifacts warnings and task problems"
    p = report["provenance"]
    if p.get("manifest") != "ok" or p.get("dev_set") != "same":
        yield "missing or unmatched manifest or dev set"
    if p.get("harness") not in ("same", "docs-only") or p.get("edited") != []:
        yield "unverified, stale or edited results"


def snapshot(entry, revision, dest):
    # A working tree can contain ignored or uncommitted outputs. Review only
    # the named commit, without touching the submitter's checkout.
    sha = subprocess.check_output(
        ["git", "-C", entry, "rev-parse", "--verify", "--end-of-options", revision + "^{commit}"],
        text=True,
    ).strip()
    subprocess.run(["git", "clone", "-q", "--local", "--no-checkout", entry, dest], check=True)
    subprocess.run(["git", "-C", dest, "checkout", "-q", "--detach", sha], check=True)
    return sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry", type=Path)
    parser.add_argument("--kit", required=True, type=Path)
    parser.add_argument("--commit", default="HEAD")
    args = parser.parse_args()
    if not (args.kit / "kit/check.py").is_file():
        parser.error("--kit must point to the Google PLE kit checkout")
    sys.path.insert(0, str(args.kit.resolve()))
    from kit import artifacts, build, check, spec

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        root = work / "entry"
        print("Reviewing", snapshot(args.entry.resolve(), args.commit, root), flush=True)
        problems = [f"missing {name}" for name in ("README.md", "LICENSE", "harness.py", "serve.py")
                    if not (root / name).is_file()]
        sub = spec.load(root)
        if reason := spec.local_only(sub.model):
            problems.append(reason)
        checker = check.Checker(root, work, {})
        checker._files(sub, build.stage(root, work / "source"))
        if not any(s.name == "files" and s.status == "pass" for s in checker.report.stages):
            problems.append("kit files stage did not pass")
        report = artifacts.review_directory(root).as_dict()
        print("Dev tasks:", report["counts"])
        problems.extend(issues(report))
        for problem in problems:
            print("BLOCK:", problem)
        if problems:
            return 1
        print("Offline checks passed. Run kit check and verify the Kaggle writeup separately.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
