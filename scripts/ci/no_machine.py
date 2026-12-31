#!/usr/bin/env python3
"""Did a run end red only because GitHub had no machine for one of its jobs? Then start that job again.

    no_machine.py <run id>            says what it finds
    no_machine.py <run id> --again    and has GitHub run the jobs without a machine again

GitHub gives up on a job that no hosted machine has taken after 15 minutes: the job is `cancelled`, with no runner and
no step, and the run is a `failure` though nothing in it was tested and found wrong. That happens to the macOS labels.
A run is started again only when all of this holds, read from GitHub's own answers:

- the run is over and ended in `failure` (one that a person or a newer push stopped ends in `cancelled`);
- every job that is neither a success nor skipped is such a job, and there is one: beside a job that really failed the
  run stays red;
- it is the newest run of its workflow on its branch, because a second attempt of an older one would stop the newer one
  where the two share a concurrency group;
- it has had fewer than ATTEMPTS attempts.

Anything GitHub refuses to answer ends in exit 1 with its words. No test is skipped and no result changed.

Provenance: written in this repository (2026-12-30). Consumer: .github/workflows/no-machine.yml.
"""
import argparse, json, os, subprocess, sys, urllib.parse

ATTEMPTS = 3


def ask(path, *more):
    r = subprocess.run(["gh", "api", path, *more], capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"no_machine.py: {path}: {r.stderr.strip() or 'gh failed'}")
    return json.loads(r.stdout) if r.stdout.strip() else None


def without_machine(job):
    return job.get("conclusion") == "cancelled" and not job.get("runner_name") and not job.get("steps")


def refusal(run, jobs, newest):
    """Why the run is not started again; None when it is."""
    if run.get("status") != "completed" or run.get("conclusion") != "failure":
        return f"it is {run.get('status')} and ended in {run.get('conclusion')}"
    bad = [job for job in jobs if job.get("conclusion") not in ("success", "skipped")]
    failed = [job["name"] for job in bad if not without_machine(job)]
    if failed:
        return "a job of it had a machine and failed: " + ", ".join(failed)
    if not bad:
        return "no job of it went without a machine"
    if newest != run["id"]:
        return f"run {newest} of the same workflow and branch is newer"
    if run["run_attempt"] >= ATTEMPTS:
        return f"it has had {run['run_attempt']} attempts"
    return None


def all_jobs(base, run):
    jobs, page = [], 1
    while True:
        answer = ask(f"{base}/runs/{run}/jobs?filter=latest&per_page=100&page={page}")
        jobs += answer["jobs"]
        if len(jobs) >= answer["total_count"]:
            return jobs
        if not answer["jobs"]:
            sys.exit(f"no_machine.py: GitHub named {answer['total_count']} jobs and gave {len(jobs)}")
        page += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=int)
    ap.add_argument("--again", action="store_true")
    args = ap.parse_args()
    repository = os.environ.get("GITHUB_REPOSITORY") or sys.exit("no_machine.py: GITHUB_REPOSITORY is not set")
    base = f"repos/{repository}/actions"
    run = ask(f"{base}/runs/{args.run}")
    branch = urllib.parse.quote(run["head_branch"] or "", safe="")
    newest = ask(f"{base}/workflows/{run['workflow_id']}/runs?branch={branch}&per_page=1")["workflow_runs"]
    jobs = all_jobs(base, args.run)
    why = refusal(run, jobs, newest[0]["id"] if newest else None)
    if why:
        print(f"run {args.run} is left as it is: {why}")
        return
    print(f"run {args.run}, attempt {run['run_attempt']}: no machine for " + ", ".join(j["name"] for j in jobs if without_machine(j)))
    if args.again:
        ask(f"{base}/runs/{args.run}/rerun-failed-jobs", "-X", "POST")
        print("started again")


if __name__ == "__main__":
    main()
