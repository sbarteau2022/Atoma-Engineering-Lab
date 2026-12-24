#!/usr/bin/env python3
"""Print how long each job and step of CI runs took, from GitHub's own record of the runs.

    step_times.py <owner>/<repository> <run id>...          asks GitHub (`gh api`, read only)
    step_times.py --saved <directory> <run id>...           reads <directory>/<run id>.json, answers saved before

One line for the run, one for each job that ran and one for each of its steps that took MIN_SECONDS or longer, tab
separated: run id, job name, step name, whole seconds, conclusion. The run's own line has `-` for both names and
counts from the first job's start to the last job's end; a job's own line has `-` for the step. A job or step that
was skipped or has no end time is left out. With `--save <directory>` the answers are also written there, one file
a run.

A run of which only some jobs were run again has no such span: GitHub lists the jobs it carried over with the
times of the attempt that ran them, so the first start and the last end are an attempt apart (run 51537732043:
nine jobs that ran from 07:38Z to 07:56Z and one that ran again at 08:37Z, 3649 s from the first start to the
last end). A carried job is one GitHub created after it started. The run's line then has `-` for the seconds and
`attempts mixed` where the conclusion goes, and the lines of its jobs and steps are as they were measured.

A run that is still going has no span either: the jobs that have ended are not the run (run 51575126945 read with
three jobs going gave 648 s, and one of the three alone then ran 1315 s). Its line has `-` and `in progress`.

Why (2026-12-24, ONE_MIND §3.3.1 Result 8): a cut or a CI rule is judged by what a pull request builds or reruns,
and the place that is written down is the run itself. The step times of that Result were read with this script; its
output for those runs is evidence/ci/step-times-2026-12-24.txt.

Provenance: written in this repository (2026-12-24).
"""
import datetime, json, pathlib, subprocess, sys

MIN_SECONDS = 3


def seconds(start, end):
    """Whole seconds between two of GitHub's timestamps, or None when either is missing."""
    if not start or not end:
        return None
    read = lambda s: datetime.datetime.strptime(s[:19], "%Y-%m-%dT%H:%M:%S")
    return int((read(end) - read(start)).total_seconds())


def rows(run_id, answer):
    """The lines for one run, from the `jobs` listing GitHub gives for it."""
    out, starts, ends, carried, going = [], [], [], False, False
    for job in answer["jobs"]:
        going |= job.get("status", "completed") != "completed"
        took = seconds(job.get("started_at"), job.get("completed_at"))
        if job.get("conclusion") == "skipped" or took is None:
            continue
        carried |= (seconds(job["started_at"], job.get("created_at")) or 0) > 0
        starts.append(job["started_at"][:19])
        ends.append(job["completed_at"][:19])
        out.append((str(run_id), job["name"], "-", took, job.get("conclusion") or ""))
        for step in job.get("steps") or []:
            took = seconds(step.get("started_at"), step.get("completed_at"))
            if step.get("conclusion") == "skipped" or took is None or took < MIN_SECONDS:
                continue
            out.append((str(run_id), job["name"], step["name"], took, step.get("conclusion") or ""))
    if not out:
        return []
    span = ("-", "in progress") if going else ("-", "attempts mixed") if carried else (seconds(min(starts), max(ends)), "")
    return [(str(run_id), "-", "-", *span)] + out


def ask(repository, run_id):
    """Every job of the run's last attempt: the listing comes a hundred jobs a page."""
    jobs, page = [], 1
    while True:
        path = f"repos/{repository}/actions/runs/{run_id}/jobs?per_page=100&page={page}"
        got = json.loads(subprocess.run(["gh", "api", path], check=True, capture_output=True, text=True).stdout)
        jobs += got["jobs"]
        if len(got["jobs"]) < 100:
            return {"jobs": jobs}
        page += 1


def main(argv):
    save = saved = None
    while len(argv) > 1 and argv[0] in ("--save", "--saved"):
        if argv[0] == "--save":
            save = pathlib.Path(argv[1])
        else:
            saved = pathlib.Path(argv[1])
        argv = argv[2:]
    repository, ids = (None, argv) if saved else (argv[0] if argv else "", argv[1:])
    if not ids or not all(i.isdigit() for i in ids) or (saved is None and repository.count("/") != 1):
        sys.exit(__doc__)
    for run_id in ids:
        answer = json.loads((saved / f"{run_id}.json").read_text()) if saved else ask(repository, run_id)
        if save:
            save.mkdir(parents=True, exist_ok=True)
            (save / f"{run_id}.json").write_text(json.dumps(answer))
        for row in rows(run_id, answer):
            print("\t".join(str(cell) for cell in row))


if __name__ == "__main__":
    main(sys.argv[1:])
