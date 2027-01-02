#!/usr/bin/env python3
"""The baseline inside a Kaggle notebook, on a model the notebook serves itself (PLE-2).

    HF_TOKEN=... python3 scripts/ple/kaggle_run.py --task wind-diaphragm-shear --repeats 3

Needs two T4 GPUs and the internet. It fetches an open model, serves it with
llama.cpp on 127.0.0.1, builds om-ple, puts nodocker.py in Docker's place and
runs scripts/ple/baseline.py. No task text goes to a model provider.
`--together` runs every repeat at once.

The harnesses run side by side unless --in-turn is given: two T4s wrote 43
tokens a second for one request and 110 for four at once (2026-12-23), so
sharing them saves GPU hours. Each of three then gets about 22 a second, a
tenth of a hosted model's speed: 45 minutes were too few for any harness to
finish the made-up task, hence the longer --minutes.

HF_TOKEN is for Google's gated dataset alone, and is dropped once the task is
on disk. It is not needed when /tmp/ple/dataset/tasks/TASK is there already.
The dataset may not be posted: the notebook must be private, which
makes its output private too.

Provenance: written in this repository (packet PLE-2, 2026-12-23).
"""

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import baseline  # noqa: E402

KIT = ("https://github.com/google-research/ple", "40357c9")
# The name it is served under, the file and the file's SHA-256.
MODEL = ("gemma-4-26b", "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/main/"
         "gemma-4-26B-A4B-it-UD-Q4_K_M.gguf",
         "f2c28b3dc4776931ac6f879e11f203dec637ea0f14267a86ec8f6165f63f293f")
SERVER = "llama.cpp=13731=cuda129*"  # conda-forge, 2026-12-27
CONTEXT = 393216  # for all requests together (measured to fit); one may have 262144
SCRATCH = pathlib.Path("/tmp/ple")


def shell(text, **kw):
    began = time.time()
    done = subprocess.run(["bash", "-o", "pipefail", "-c", text], capture_output=True, text=True, check=False, **kw)
    print(f"[{time.time() - began:.0f}s] {text[:110]}", flush=True)
    if done.returncode:
        raise RuntimeError(f"{text[:200]}\n{(done.stdout + done.stderr)[-3000:]}")


def side_by_side(*jobs):
    failed = []

    def guard(job):
        try:
            job()
        except Exception as e:  # noqa: BLE001 - told below
            failed.append(e)

    threads = [threading.Thread(target=guard, args=(j,)) for j in jobs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if failed:
        sys.exit("\n".join(map(str, failed)))


def serve(log):
    server = subprocess.Popen(
        [SCRATCH / "llama" / "bin" / "llama-server", "-m", SCRATCH / "model.gguf", "--alias", MODEL[0],
         "-ngl", "99", "-c", str(CONTEXT), "-np", "6", "--kv-unified", "-fa", "on", "--jinja",
         "--chat-template-kwargs", '{"enable_thinking":true}', "--metrics",
         "--host", "127.0.0.1", "--port", "8080"], stdout=log, stderr=log)
    for _ in range(600):
        if server.poll() is not None:
            break
        try:
            with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=2) as r:
                if json.load(r)["status"] == "ok":
                    return server
        except OSError:
            time.sleep(1)
    sys.exit(f"the model server did not start: {pathlib.Path(log.name).read_text()[-3000:]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", default="wind-diaphragm-shear")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--minutes", type=int, default=150)
    ap.add_argument("--hours", type=float, default=8.5, help="for the runs, setting up not counted")
    ap.add_argument("--arms", default="rust-solo,rust-team,google")
    ap.add_argument("--in-turn", action="store_true", help="one harness at a time")
    ap.add_argument("--together", action="store_true", help="every repeat at once")
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("/kaggle/working/baseline"))
    a = ap.parse_args()
    SCRATCH.mkdir(exist_ok=True)
    if not shutil.which("uv"):
        shell(f"{sys.executable} -m pip install -q uv")

    side_by_side(
        lambda: baseline.fetch(a.task, SCRATCH / "dataset"),
        lambda: shell(f"git clone -q {KIT[0]} {SCRATCH}/kit && git -C {SCRATCH}/kit checkout -q {KIT[1]}"),
        lambda: shell(f"curl -sSLf --retry 5 -o {SCRATCH}/model.gguf {MODEL[1]} && "
                      f"echo '{MODEL[2]}  {SCRATCH}/model.gguf' | sha256sum -c --quiet"),
        lambda: shell(f"curl -sSLf https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C {SCRATCH} "
                      f"bin/micromamba && CONDA_OVERRIDE_CUDA=12.9 {SCRATCH}/bin/micromamba create -y -q "
                      f"-r {SCRATCH}/mamba -p {SCRATCH}/llama -c conda-forge '{SERVER}'"),
        lambda: shell("curl -sSLf https://sh.rustup.rs | sh -s -- -y -q --profile minimal && "
                      "$HOME/.cargo/bin/cargo build --release --locked -p om-ple --bins --examples",
                      cwd=baseline.LAB),
    )
    os.environ.pop("HF_TOKEN", None)
    tools = SCRATCH / "tools"
    tools.mkdir(exist_ok=True)
    docker = tools / "docker"
    docker.unlink(missing_ok=True)
    docker.write_text(f"#!/bin/sh\nexec /usr/bin/env python3 -S {baseline.LAB}/scripts/ple/nodocker.py \"$@\"\n")
    docker.chmod(0o755)
    os.environ.update(PATH=f"{tools}:{pathlib.Path.home()}/.cargo/bin:{os.environ['PATH']}",
                      NODOCKER_HOME=str(SCRATCH / "nodocker"), MODEL_API_KEY="none")
    with open(SCRATCH / "server.log", "w") as log:
        server = serve(log)
        try:
            subprocess.run([sys.executable, baseline.LAB / "scripts" / "ple" / "baseline.py", "--kit", SCRATCH / "kit",
                            "--out", a.out, "--model", MODEL[0], "--base-url", "http://127.0.0.1:8080/v1",
                            "--task", a.task, "--cache", SCRATCH / "dataset", "--minutes", str(a.minutes),
                            "--arms", a.arms, "--repeats", str(a.repeats), "--hours", str(a.hours),
                            # Three leads shorten their history at about 100,000 tokens each, which
                            # leaves room in the server's context for subagents.
                            "--window", "125000", "--max-output", "32000", "--effort", "high", "--no-library", "--plain-image", "--stop-if-empty",
                            *(["--in-turn"] if a.in_turn else []), *(["--together"] if a.together else [])],
                           check=True)
        finally:
            server.terminate()
            subprocess.run(["bash", "-c", f"nvidia-smi --query-gpu=memory.used --format=csv; "
                            f"grep -ciE 'context size|failed to find|n_tokens = 0, trunc' {SCRATCH}/server.log; "
                            f"grep -E ' [EW] ' {SCRATCH}/server.log | grep -v 'cancel task' | tail -n 25"], check=False)
            subprocess.run(["rm", "-rf", a.out / "venv", a.out / "image"], check=False)


if __name__ == "__main__":
    main()
