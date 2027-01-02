#!/usr/bin/env python3
"""One dev task, several harnesses, the same constraints (PLE-2).

    MODEL_API_KEY=... HF_TOKEN=... python3 scripts/ple/baseline.py \\
        --kit ../ple --out runs/baseline --model Beam-1.0-501B-A23B \\
        --base-url https://api.reflection.ai/openai/v1

Runs, side by side and each in a fresh container of the task's image:

    rust-solo   om-ple with no subagents
    rust-adaptive   om-ple with task-dependent worker limits
    rust-team   om-ple with a fixed brigade at the entry worker ceiling
    google      the kit's own reference harness, sample_submissions/custom-openai

Every one meets the same evaluator (crates/om-ple/examples/one_task.rs), the
same model, reasoning effort, output limit, time limit and container, and is
then scored by the task's own grader (tests/test.sh) with no network. Only
tasks graded by code ("grading: checks") can be run: no judge is called.

`--task pump-station-package` is a task made up in this repository
(scripts/ple/tasks), for a model API that may not see the dataset.

`--in-turn` runs one harness at a time, for a model or a machine that several
would have to share, and `--repeats` runs each more than once; the order
turns by one each time. `--together` runs every repeat at once instead, for a
machine paid by the hour. scripts/ple/kaggle_run.py uses all three.

A task folder without `tests/` is run but not scored: the file each harness
hands in is kept as `submission/file` and its SHA-256 is printed. Its score
comes later, from a folder that has them, with no model:

    python3 scripts/ple/baseline.py --task ... --cache ... --out runs/score \\
        --plain-image --score runs/baseline/rust-solo.1/submission/file

So a machine can be given the brief and its inputs alone, and nobody need open
a grader before the file it judges is fixed.

What it is not: a leaderboard number. Google's runs give a task 6 hours and go
through Harbor and an egress proxy; this gives --minutes, and calls the model
from this machine. One run of one task orders nothing.

The dataset may be used with a model API that does not train on its inputs,
and may not be posted anywhere (its card, read 2026-12-22): keep --out out of
git. Keys come from the environment only; behind a proxy that puts the key in,
any placeholder will do.

Provenance: written in this repository (packet PLE-2, 2026-12-22).
"""

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import tomllib
import urllib.error
import urllib.request

LAB = pathlib.Path(__file__).resolve().parents[2]
DATASET = "google/physical-engineerings-last-exam"
COLUMNS = ("score", "delivered", "sha256", "seconds", "model_calls", "requests", "input_tokens",
           "cache_read_tokens", "output_tokens", "ended")
READERS = LAB / "crates" / "om-ple" / "readers"
CA = os.environ.get("SSL_CERT_FILE", "")


def sh(*argv, **kw):
    return subprocess.run([str(a) for a in argv], check=True, **kw)


def brigade():
    """The number of engineers at once that the entry itself states; 3 where
    the entry runs the lead alone, so that the arm still measures a brigade."""
    text = (LAB / "crates" / "om-ple" / "entry" / "submission.yaml").read_text()
    [n] = re.findall(r'(?m)^  OM_PLE_SUBAGENTS: "(\d+)"$', text)
    return "3" if n == "0" else n


def wanted(task, grader):
    """Which of the dataset's files a run of `task` is given."""
    return ["--include", f"tasks/{task}/*", *([] if grader else ["--exclude", f"tasks/{task}/tests/*"])]


def fetch(task, cache, grader=True):
    """The task's folder: one made up here, or one of the gated dataset."""
    own = LAB / "scripts" / "ple" / "tasks" / task
    if (own / "task.toml").is_file():
        return own
    folder = cache / "tasks" / task
    if not (folder / "task.toml").is_file():
        env = {**os.environ, "HF_HUB_DISABLE_XET": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}
        sh("uvx", "--from", "huggingface_hub", "hf", "download", DATASET, "--repo-type",
           "dataset", *wanted(task, grader), "--local-dir", cache, env=env)
    return folder


def workdir_of(toml, folder):
    """Where the commands start: as the task says, else as its image does."""
    if "workdir" in toml["environment"]:
        return toml["environment"]["workdir"]
    text = (folder / "environment" / "Dockerfile").read_text()
    found = re.findall(r"(?m)^WORKDIR\s+(\S+)\s*$", text)
    if not found:
        sys.exit(f"{folder.name}: neither task.toml nor the Dockerfile names a working directory")
    return found[-1]


def groups(arms, repeats, in_turn, together):
    """The runs that share the machine, one list after the other."""
    turns = []
    for turn in range(repeats):
        at = turn % len(arms)
        turns.append([arm if repeats == 1 else f"{arm}.{turn + 1}" for arm in arms[at:] + arms[:at]])
    if together:
        return [[name for names in turns for name in names]]
    return [[name] for names in turns for name in names] if in_turn else turns


def recipe(text, ca):
    """The task's Dockerfile for this machine. Behind a proxy that reads TLS
    every stage is given the proxy's certificate, as build arguments that end
    with the build: the image is the task's own, with one file more in /tmp."""
    if not ca:
        return text
    trust = "COPY ca.pem /tmp/ca.pem\n" + "".join(
        f"ARG {name}=/tmp/ca.pem\n" for name in ("PIP_CERT", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"))
    return re.sub(r"(?im)^(FROM\s.*\n)", lambda m: m.group(1) + trust, text)


def image(task, folder, scratch, plain):
    """The task's image. Its grader's image has the same packages, so one does
    for both."""
    ctx, tag = scratch / "image", f"ple-{task}"
    shutil.copytree(folder / "environment", ctx, dirs_exist_ok=True)
    if plain or not CA:
        sh("docker", "build", "-t", tag, ctx)
        return tag
    shutil.copy(CA, ctx / "ca.pem")
    (ctx / "Dockerfile").write_text(recipe((ctx / "Dockerfile").read_text(), ca=True))
    proxy = os.environ.get("HTTPS_PROXY", "")
    args = [x for k in ("HTTPS_PROXY", "https_proxy") if proxy for x in ("--build-arg", f"{k}={proxy}")]
    sh("docker", "build", "--network", "host", *args, "-t", tag, ctx)
    return tag


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(port, server, log):
    for _ in range(300):
        if server.poll() is not None:
            break
        try:
            socket.create_connection(("127.0.0.1", port), 1).close()
            return
        except OSError:
            time.sleep(0.2)
    sys.exit(f"a harness did not start; see {log}")


def ask_model(base, model):
    """One small call, so a wrong name or key shows before the clock runs."""
    body = {"model": model, "stream": False, "max_completion_tokens": 2000,
            "messages": [{"role": "user", "content": "Reply with the word ready."}]}
    req = urllib.request.Request(
        base.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
        {"Content-Type": "application/json", "User-Agent": "om-ple",
         "Authorization": "Bearer " + os.environ["MODEL_API_KEY"]})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            print("model:", json.load(r)["choices"][0]["message"].get("content"), flush=True)
    except urllib.error.HTTPError as e:
        sys.exit(f"the model endpoint refused a small call: {e.code} {e.read()[:500]!r}")


# What ends a run for want of money: the cap of whoever pays, or the limit or
# the balance of the account behind the key.
NO_MONEY = (b"spend cap reached", b"API usage limits", b"credit balance is too low")


def cut_off(folder):
    """Whether money ended the run that left its logs in `folder`. The client
    may see only a harness that is done."""
    logs = b"".join((folder / f).read_bytes() for f in ("serve.log", "transcript.log") if (folder / f).exists())
    return any(words in logs for words in NO_MONEY)


def shipped(tag, artifacts):
    """The SHA-256 of what the task's own image holds at each of `artifacts`: a
    stub that comes with a task is not what a run hands in."""
    box = f"ple-shipped-{os.getpid()}"
    sh("docker", "create", "--name", box, tag, stdout=subprocess.DEVNULL)
    try:
        with tempfile.TemporaryDirectory() as folder:
            return {digest for i, artifact in enumerate(artifacts)
                    for digest in [take(box, [artifact], pathlib.Path(folder) / str(i))[1]] if digest}
    finally:
        subprocess.run(["docker", "rm", "-f", box], stdout=subprocess.DEVNULL, check=False)


def take(container, artifacts, out, shipped=()):
    """What the container holds at the first of `artifacts` that is there, its
    SHA-256 and which one it was. What the task shipped and nobody changed is
    not taken."""
    held = out / "submission"
    held.mkdir(parents=True)
    file = held / "file"
    for artifact in artifacts:
        # -L: what a link names, and not the link.
        got = subprocess.run(["docker", "cp", "-L", f"{container}:{artifact}", file], capture_output=True, check=False)
        if got.returncode == 0:
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            if digest not in shipped:
                return file, digest, artifact
            file.unlink()
    return None, None, None


def observed(container, out, binaries):
    """Has observe.py audit the run's record against the files handed in, and
    gives its verdict. The report is observability.json; a run is never lost to it."""
    try:
        record, = (out / "records").iterdir()
        facts = json.loads((record / "facts.json").read_text())
        for line in facts["files"].splitlines() if isinstance(facts["files"], str) else []:
            path = line.split("  ", 1)[1]
            there = out / "handed" / pathlib.PurePosixPath(path).relative_to(facts["workdir"])
            there.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["docker", "cp", "-L", f"{container}:{path}", there], capture_output=True, check=True)
        done = subprocess.run([sys.executable, "-I", "-B", LAB / "scripts" / "ple" / "observe.py", record, out / "handed",
                               "--bin", binaries], capture_output=True, text=True, timeout=400, check=False)
        (out / "observability.json").write_text(done.stdout)
        said = json.loads(done.stdout)
    except (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError) as e:
        return {"status": "error", "problems": [str(e)]}
    return {"status": said["status"], "replayed": said.get("replay_verified"), "problems": said["problems"]}


def grade(tag, folder, container, artifact, file, out):
    """Runs the task's grader on `file`, or on nothing if there is none."""
    judge = f"{container}-grade"
    sh("docker", "create", "--name", judge, "--network", "none", "--cpus", "4", "--memory", "8g",
       tag, "bash", "/tests/test.sh", stdout=subprocess.DEVNULL)
    try:
        logs = out / "verifier"
        logs.mkdir()
        sh("docker", "cp", folder / "tests", f"{judge}:/tests")
        # `docker cp SRC/. DST` makes the last directory of DST.
        empty = out / "logs" / "verifier"
        empty.mkdir(parents=True)
        sh("docker", "cp", out / "logs", f"{judge}:/logs")
        if file:
            sh("docker", "cp", file, f"{judge}:{artifact}")
        with open(out / "grader.log", "wb") as f:
            subprocess.run(["docker", "start", "-a", judge], stdout=f, stderr=f, check=False, timeout=4800)
        sh("docker", "cp", f"{judge}:/logs/verifier/.", logs)
    finally:
        subprocess.run(["docker", "rm", "-f", judge], stdout=subprocess.DEVNULL, check=False)
    return reward_of(logs)


def reward_of(logs):
    """The score a grader left: a number in reward.txt, or `reward` in
    reward.json, as the competition's runner takes either. None if the grader
    says it failed or left neither."""
    if (logs / "GRADER_FAILED.txt").exists():
        return None
    if (logs / "reward.txt").exists():
        return float((logs / "reward.txt").read_text())
    if (logs / "reward.json").exists():
        return float(json.loads((logs / "reward.json").read_text())["reward"])
    return None


def task_of(task, cache, grader=True):
    """The task's folder, the places it may leave its file (some name two) and
    where its commands start."""
    folder = fetch(task, cache, grader)
    toml = tomllib.loads((folder / "task.toml").read_text())
    if toml["metadata"]["grading"] != "checks":
        sys.exit(f"{task} needs an LLM judge, which this script does not call")
    if not toml["artifacts"]:
        sys.exit(f"{task} names no file to hand in")
    return folder, toml["artifacts"], workdir_of(toml, folder)


def graded(folder, no_grader):
    """Whether a run scores its files itself: the grader is there, and the run
    was not told to leave it for later."""
    return (folder / "tests").is_dir() and not no_grader


def score(task, cache, file, out, plain, at=None):
    """Scores one file that a run without a grader left behind, put where the
    run left it (`at`) or else at the first place the task names."""
    folder, artifacts, _ = task_of(task, cache)
    if not (folder / "tests").is_dir():
        sys.exit(f"{folder} has no tests/: score from a folder that holds the task's grader")
    print("sha256", hashlib.sha256(file.read_bytes()).hexdigest(), flush=True)
    value = grade(image(task, folder, out, plain), folder, f"ple-{out.name}", at or artifacts[0], file, out)
    if value is None:
        sys.exit(f"the grader gave no score; see {out / 'grader.log'}")
    print("score", value)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kit", type=pathlib.Path, help="a clone of google-research/ple")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="a new folder, outside git")
    ap.add_argument("--model")
    ap.add_argument("--base-url")
    ap.add_argument("--task", default="wind-diaphragm-shear")
    ap.add_argument("--minutes", type=int, default=45)
    ap.add_argument("--effort", default="max",
                    help="reasoning effort of every harness; max is what the published results used")
    ap.add_argument("--max-output", type=int, default=64000,
                    help="the most tokens of one reply, thinking included")
    ap.add_argument("--no-library", action="store_true", help="run om-ple without its engineering library")
    ap.add_argument("--verified-reset", action=argparse.BooleanOptionalAction, default=False,
                    help="require a checked context readback for all Rust arms")
    ap.add_argument("--arms", default="rust-solo,rust-adaptive,google")
    ap.add_argument("--cache", type=pathlib.Path, help="where the dataset's tasks are kept, outside git")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--in-turn", action="store_true", help="one harness at a time")
    ap.add_argument("--together", action="store_true", help="every repeat at once")
    ap.add_argument("--score", type=pathlib.Path, help="score this file and run nothing else")
    ap.add_argument("--at", help="with --score: where in the container the run left the file")
    ap.add_argument("--no-grader", action="store_true",
                    help="fetch the task without its tests/ and score nothing: its file is hashed here and scored later")
    ap.add_argument("--hours", type=float, default=1000, help="start no run that could end later than this")
    ap.add_argument("--stop-if-empty", action="store_true",
                    help="no further repeat after one in which no harness delivered a file")
    ap.add_argument("--window", type=int, default=302144,
                    help="the context every harness is told it has, the longest reply included")
    ap.add_argument("--plain-image", action="store_true",
                    help="build the task's Dockerfile as it is, where no proxy stands before the package indexes")
    a = ap.parse_args()
    # Told to stop, it still stops what it started.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    out = a.out.resolve()
    if a.score:
        out.mkdir(parents=True)
        return score(a.task, a.cache or out.parent / "dataset", a.score.resolve(), out, a.plain_image, a.at)
    if not (a.kit and a.model and a.base_url):
        ap.error("a run needs --kit, --model and --base-url")
    if a.in_turn and a.together:
        ap.error("--in-turn and --together exclude each other")
    if not os.environ.get("MODEL_API_KEY"):
        sys.exit("MODEL_API_KEY is not set (behind a proxy that puts the key in, any placeholder)")
    out.mkdir(parents=True)
    arms = a.arms.split(",")

    target = LAB / "target" / "release"
    sh("cargo", "build", "--release", "--locked", "-p", "om-ple", *([] if a.no_library else ["--features", "library"]),
       "--bins", "--examples", cwd=LAB)
    sh("cargo", "build", "--release", "--locked", "-p", "om-telemetry", "--example", "run_times", cwd=LAB)
    sample = a.kit.resolve() / "sample_submissions" / "custom-openai"
    venv = out / "venv"
    if "google" in arms:
        sh("uv", "venv", "-q", "--python", "3.12", venv)
        sh("uv", "pip", "install", "-q", "--python", venv / "bin" / "python", "-r", sample / "requirements.txt")
    if any(arm.startswith("rust") for arm in arms):
        # The document readers, as entry/install.sh sets them up: no run goes without them.
        sh("uv", "venv", "-q", "--managed-python", "--python", "3.12.13", out / "readers-venv")
        sh("uv", "pip", "install", "-q", "--python", out / "readers-venv" / "bin" / "python",
           "--require-hashes", "--no-deps", "-r", READERS / "requirements.txt")
        if not a.no_library:
            # As entry/install.sh makes it.
            sh(target / "om-ple", "library", LAB / "crates" / "om-ple" / "library" / "passages.jsonl.z", out / "library")
    ask_model(a.base_url, a.model)

    folder, artifacts, workdir = task_of(a.task, a.cache or out.parent / "dataset", not a.no_grader)
    tag = image(a.task, folder, out, a.plain_image)
    stubs = shipped(tag, artifacts)

    ours = [target / "om-ple"]
    commands = {"rust-solo": (ours, "0"), "rust-team": (ours, brigade()), "rust-adaptive": (ours, brigade()),
                "google": ([venv / "bin" / "python", sample / "serve.py"], "0")}
    table, began = {}, time.time()

    def play(names):
        """Runs these side by side and grades them; adds them to the table."""
        running, servers = {}, []
        try:
            for name in names:
                argv, subagents = commands[name.partition(".")[0]]
                d = out / name
                d.mkdir()
                port, box = free_port(), f"ple-{out.name}-{name}"
                env = {**os.environ, "PORT": str(port), "MODEL_NAME": a.model, "MODEL_BASE_URL": a.base_url,
                       # Both harnesses: the same effort, output limit and size at which history is shortened.
                       "REASONING_EFFORT": a.effort, "OM_PLE_REASONING_EFFORT": a.effort,
                       "MAX_OUTPUT_TOKENS": str(a.max_output), "OM_PLE_MAX_OUTPUT_TOKENS": str(a.max_output),
                       "COMPACT_AT_TOKENS": str((a.window - a.max_output) * 878 // 1000), "OM_PLE_CONTEXT_WINDOW": str(a.window),
                       "OM_PLE_SUBAGENTS": subagents,
                       "OM_PLE_VERIFIED_RESET": str(a.verified_reset).lower(),
                       "OM_PLE_ADAPTIVE": str(name.partition(".")[0] == "rust-adaptive").lower(),
                       "OM_PLE_PYTHON": str(out / "readers-venv" / "bin" / "python"),
                       "OM_PLE_READERS": str(READERS),
                       "OM_PLE_LIBRARY": "" if a.no_library else str(out / "library"), "TMPDIR": str(d), "OM_PLE_RECORDS": str(d / "records")}
                log = open(d / "serve.log", "wb")
                server = subprocess.Popen([str(x) for x in argv], env=env, stdout=log, stderr=log)
                servers.append(server)
                wait_for(port, server, d / "serve.log")
                sh("docker", "run", "-d", "--name", box, "--network", "none", "--cpus", "4", "--memory", "8g",
                   tag, "sleep", "infinity", stdout=subprocess.DEVNULL)
                running[name] = (box, d, port)
            clients = [subprocess.Popen(
                [str(x) for x in (target / "examples" / "one_task", f"127.0.0.1:{port}", box, workdir,
                                  folder / "instruction.md", a.minutes * 60, d / "result.json")],
                stdout=open(d / "transcript.log", "wb"), stderr=subprocess.STDOUT)
                for box, d, port in running.values()]
            print(f"{', '.join(names)}: at most {a.minutes} minutes; follow {out}/*/transcript.log", flush=True)
            for c in clients:
                c.wait()
            for name, (box, d, _) in running.items():
                sh("docker", "stop", "-t", "1", box, stdout=subprocess.DEVNULL)
                r = json.loads((d / "result.json").read_text())
                file, r["sha256"], r["artifact"] = take(box, artifacts, d, stubs)
                r["delivered"] = file is not None
                # A run the payer's own limit ended is not a finished one, whatever the client saw.
                r["cut_off"] = cut_off(d)
                if r["cut_off"]:
                    print(f"{name}: CUT OFF, the money ended; not a fair score", flush=True)
                if name.startswith("rust"):
                    # The telemetry of the run, compiled before anything is graded.
                    r["telemetry"] = observed(box, d, target)
                    print(f"{name}: telemetry {r['telemetry']['status']}, replay verified: {r['telemetry'].get('replayed')}, "
                          f"{len(r['telemetry']['problems'])} to review in {d}/observability.json", flush=True)
                here = graded(folder, a.no_grader)
                r["score"] = grade(tag, folder, box, r["artifact"] or artifacts[0], file, d) if here else None
                table[name] = r
                print(name, *(r.get(c) for c in COLUMNS), sep=" | ", flush=True)
        finally:
            for s in servers:
                s.terminate()
            for name, (box, _, _) in running.items():
                # The container holds the only copy until the file was taken.
                done = name in table and table[name]["delivered"]
                subprocess.run(["docker", *(["rm", "-f"] if done else ["stop", "-t", "1"]), box], stdout=subprocess.DEVNULL, check=False)
                if not done:
                    print(f"no file was taken from {name}; its container is kept, with what it left: {box}", flush=True)
        (out / "results.json").write_text(json.dumps(
            {"task": a.task, "model": a.model, "effort": a.effort, "minutes": a.minutes,
             "max_output": a.max_output, "library": not a.no_library,
             "rust_verified_reset": a.verified_reset, "arms": table}, indent=1))

    print("harness", *COLUMNS, sep=" | ", flush=True)
    if not graded(folder, a.no_grader):
        print("no grader for this run: nothing is scored here", flush=True)
    todo, per_turn = groups(arms, a.repeats, a.in_turn, a.together), len(arms) if a.in_turn else 1
    for i, group in enumerate(todo):
        # A run is followed by its grading, a few minutes at most.
        if time.time() - began + a.minutes * 60 + 300 > a.hours * 3600:
            print(f"{', '.join(group)}: not started, the hours are used up", flush=True)
            continue
        play(group)
        if a.stop_if_empty and (i + 1) % per_turn == 0:
            names = [n for g in todo[i + 1 - per_turn:i + 1] for n in g]
            if not any(table[n]["delivered"] for n in names if n in table):
                print(f"{', '.join(names)}: no file delivered, so no further round is run", flush=True)
                break

    def rounds(arm):
        return [table.get(arm if a.repeats == 1 else f"{arm}.{i + 1}") for i in range(a.repeats)]

    for arm in arms:
        rows = [row for row in rounds(arm) if row is not None]
        good = [row["score"] for row in rows if row["score"] is not None]
        print(f"{arm}: completed {len(rows)}/{a.repeats}, ungraded {len(rows) - len(good)}, "
              f"no file {sum(not row['delivered'] for row in rows)}")
        if good:
            print(f"{arm}: mean {sum(good) / len(good):.3f} of {len(good)} graded runs, "
                  f"from {min(good):.3f} to {max(good):.3f}")
        if arm != "google" and "google" in arms:
            deltas = [r["score"] - g["score"] for r, g in zip(rounds(arm), rounds("google"))
                      if r and g and r["score"] is not None and g["score"] is not None]
            mean = f"{sum(deltas) / len(deltas):+.3f}" if deltas else "n/a"
            print(f"{arm} vs google: {len(deltas)}/{a.repeats} jointly graded rounds, "
                  f"mean difference {mean}, lower in {sum(d < 0 for d in deltas)}")


if __name__ == "__main__":
    main()
