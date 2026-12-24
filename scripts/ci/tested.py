#!/usr/bin/env python3
"""Has a green pull request run already tested this very change? Then main's run need not test it again.

    tested.py --base <commit>          names the change <commit>..HEAD
    tested.py --base <commit> --look   and asks GitHub for a green pull request run of it (main, after a merge)

A change is named by its two trees, before and after: scope.py reads nothing else, so two runs of the same change run
the same jobs and the same tests. Every run keeps its crate map as an artifact called `crate-map-<name>`, and that is
how a later run finds it. After a merge main's run is such a second run whenever main did not move between the pull
request's last run and the merge: 19 of the 24 runs on main of 2026-12-23 and -24, 766 of their 965 minutes (ONE_MIND
§3.3.1, Result 11).

A run counts when it is a pull_request run of gate.yml in this repository, it ended in success, and its head is a
parent of HEAD. Anything else, an answer that is no list and a question GitHub refuses included, finds nothing, says
why, and main runs its own tests.

When GITHUB_OUTPUT is set it gets `change`, the name, and `run`, the number of the run found or nothing.

Provenance: written in this repository (2026-12-24). Consumer: the scope job of .github/workflows/gate.yml.
"""
import argparse, hashlib, json, os, pathlib, subprocess, sys

WORKFLOW = ".github/workflows/gate.yml"


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout.strip()


def change(root, base):
    trees = [git(root, "rev-parse", "--verify", f"{rev}^{{tree}}") for rev in (base, "HEAD")]
    return hashlib.sha256(" ".join(trees).encode()).hexdigest()


def refusal(run, repository, parents):
    """Why this run (GitHub's answer for it) does not stand for the change; None when it does."""
    home = (run.get("head_repository") or {}).get("full_name") or ""
    if home.lower() != repository.lower():
        return "it is of another repository"
    if (run.get("path") or "").split("@")[0] != WORKFLOW or run.get("event") != "pull_request":
        return "it is no pull request run of the gate"
    if run.get("conclusion") != "success":
        return f"it ended in {run.get('conclusion')}"
    if run.get("head_sha") not in parents:
        return "its commit is no parent of this one"
    return None


def ask(path):
    """GitHub's answer; the text of the refusal when there is none."""
    r = subprocess.run(["gh", "api", path], capture_output=True, text=True)
    if r.returncode:
        return None, r.stderr.strip() or "gh failed"
    try:
        return json.loads(r.stdout), None
    except json.JSONDecodeError:
        return None, "the answer is no JSON"


def look(repository, name, parents):
    """(the number of a run that stands for the change, None) or (None, why there is none)"""
    listed, why = ask(f"repos/{repository}/actions/artifacts?name=crate-map-{name}&per_page=100")
    if why:
        return None, why
    kept = listed.get("artifacts") if isinstance(listed, dict) else None
    runs = sorted({a["workflow_run"]["id"] for a in kept or [] if a.get("workflow_run")}, reverse=True)
    if not runs:
        return None, "no run kept a crate map under this name"
    said = []
    for run in runs:
        answer, why = ask(f"repos/{repository}/actions/runs/{run}")
        why = why or refusal(answer, repository, parents)
        if why is None:
            return run, None
        said.append(f"run {run}: {why}")
    return None, "; ".join(said)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--look", action="store_true")
    ap.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[2])
    args = ap.parse_args()
    name, run = change(args.root, args.base), None
    print(f"change {name}")
    if args.look:
        repository = os.environ.get("GITHUB_REPOSITORY") or sys.exit("tested.py: GITHUB_REPOSITORY is not set")
        run, why = look(repository, name, git(args.root, "log", "-1", "--format=%P").split())
        print(f"tested before by run https://github.com/{repository}/actions/runs/{run}" if run else f"not tested before: {why}")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"change={name}\nrun={run or ''}\n")


if __name__ == "__main__":
    main()
