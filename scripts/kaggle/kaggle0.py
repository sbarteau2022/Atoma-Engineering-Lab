"""KAGGLE-0, step 1: the MLX executor on a free Kaggle T4 (ONE_MIND.md §8.4.24).

Provenance: written in this repository (2026-12-22, packets PORT-2 and KAGGLE-0). No source counterpart.

A Kaggle "script" kernel (GPU T4, internet on). It checks correctness and that every part engages; it is not a
timing run (a T4 is not the chip any baseline row was taken on). Steps, each logged to /kaggle/working/out:
  0. the machine: nvidia-smi, glibc, cores, memory
  1. Rust (rustup, stable) and MLX 0.32.5 for CUDA 12 (`mlx[cuda12]`, the version the PROVEN rows name)
  2. the repository at REF, and the two PROVEN Qwen3.5-0.8B checkpoints from Hugging Face
  3. the PR-MLX-3 parity runner built with OM_MLX_DEVICE=cuda; all 13 cases, gather read, both checkpoints,
     twice (A and B: the same bits twice is the replay check); then port0_compare.py against the M1's committed
     run and the cloud CPU run
  4. the `mlx` tests of om-engine-sys, om-core and om-drive with both checkpoints present
Every step runs even if an earlier one failed, so one run brings back as much as it can; the summary file lists
each step's exit status. Nothing here passes or fails a gate: the outputs are read afterwards.

Not yet in this notebook (ONE_MIND §8.4.24): om-server with the regulator under an om-loop harness run needs
PORT-1 (accelerator record and kernel-set key off Metal); until then attach refuses with hole Accel01. Our custom
kernels (paged SDPA, qmv_rows, torus) are Metal only and are not exercised here.
"""
import os
import subprocess
import sys
import time

REPO = "https://github.com/sbarteau2022/Atoma-Engineering-Lab.git"
REF = os.environ.get("KAGGLE0_REF", "claude/project-thread-xk6xsc")
OUT = "/kaggle/working/out"
WORK = "/kaggle/temp" if os.path.isdir("/kaggle/temp") else "/tmp/k0"
CHECKPOINTS = {
    "8bit": ("mlx-community/Qwen3.5-0.8B-8bit",
             "7c337305ca5f3e0bd72b1e44a7e76d1d73052ffbfddb85e071b24c232c509d93"),
    "4bit": ("mlx-community/Qwen3.5-0.8B-4bit",
             "b4e3f20b0fa40db5736291506428343ad0c1ea2fb9a376472a8c6ef4d547e469"),
}
status = []


def step(name, cmd, env=None, timeout=3 * 3600):
    """Run one shell step, its output to OUT/<name>.log; record its exit status and wall time."""
    t0 = time.time()
    log = os.path.join(OUT, name + ".log")
    with open(log, "w") as f:
        try:
            rc = subprocess.run(["bash", "-lc", cmd], stdout=f, stderr=subprocess.STDOUT,
                                env=env, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    status.append((name, rc, round(time.time() - t0)))
    print(f"[kaggle0] {name}: exit {rc} in {status[-1][2]} s", flush=True)
    return rc == 0


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(WORK, exist_ok=True)
    env = dict(os.environ)
    env["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + env["PATH"]

    step("0-machine", "nvidia-smi; ldd --version | head -1; nproc; free -g; python3 --version", env)
    step("1-rust", "curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal && ~/.cargo/bin/rustc -V", env)
    step("1-mlx", f"python3 -m venv {WORK}/mlx && {WORK}/mlx/bin/pip install --quiet 'mlx[cuda12]==0.32.5' "
         f"huggingface_hub && {WORK}/mlx/bin/python -I -c 'import mlx.core as mx; print(mx.__version__, "
         f"mx.default_device(), mx.is_available(mx.gpu))'", env)
    root = subprocess.run([f"{WORK}/mlx/bin/python", "-I", "-c",
                           "import mlx.core, os; print(os.path.dirname(mlx.core.__file__))"],
                          capture_output=True, text=True).stdout.strip()
    env.update(OM_MLX_ROOT=root, OM_MLX_DEVICE="cuda", OM_MLX_VERSION="0.32.5",
               CARGO_TARGET_DIR=f"{WORK}/target")

    lab = f"{WORK}/lab"
    step("2-clone", f"git clone --quiet --branch {REF} {REPO} {lab} && git -C {lab} rev-parse HEAD", env)
    for label, (repo, _) in CHECKPOINTS.items():
        step(f"2-weights-{label}", f"{WORK}/mlx/bin/python -I -c \"from huggingface_hub import snapshot_download; "
             f"print(snapshot_download('{repo}', local_dir='{WORK}/models/{label}'))\"", env)
        env[f"OM_MLX_MODEL_{label.upper()}"] = f"{WORK}/models/{label}"

    parity = f"{lab}/sandbox/mlx-executor/parity"
    step("3-build-parity", f"cd {parity} && cargo build --release", env)
    binary = f"{WORK}/target/release/sandbox-mlx-executor-parity"
    commit = subprocess.run(["git", "-C", lab, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    for label, (_, digest) in CHECKPOINTS.items():
        for run in ("A", "B"):
            d = f"{WORK}/runs/{label}/{run}"
            step(f"3-mlx2-{label}-{run}",
                 f"mkdir -p {d} && cd {lab} && {binary} mlx2 {WORK}/models/{label} {digest} "
                 f"evidence/m1/mlx3/cases-mlx3.txt {d} {label} gather-sdpa {commit} vision_tower. && "
                 f"cp {d}/{label}-ours.txt {OUT}/{label}-ours-{run}.txt", env)
        step(f"3-replay-{label}", f"cmp {OUT}/{label}-ours-A.txt {OUT}/{label}-ours-B.txt && echo identical", env)
        step(f"3-compare-{label}",
             f"cd {lab} && python3 -I -B scripts/verify/port0_compare.py "
             f"evidence/m1/mlx3/run/gather-sdpa/{label}-ours-A.txt {OUT}/{label}-ours-A.txt {WORK}/runs/{label}/A "
             f"&& echo '--- against the cloud CPU run' && python3 -I -B scripts/verify/port0_compare.py "
             f"evidence/cloud/port0/{label}-ours-A.txt {OUT}/{label}-ours-A.txt {WORK}/runs/{label}/A", env)

    step("4-tests", f"cd {lab} && cargo test --no-fail-fast -p om-engine-sys -p om-core -p om-drive "
         f"--features om-engine-sys/mlx,om-core/mlx,om-drive/mlx -- --test-threads=1", env)

    with open(os.path.join(OUT, "summary.txt"), "w") as f:
        f.write(f"KAGGLE-0 step 1, ref {REF}, commit {commit}\n")
        for name, rc, secs in status:
            f.write(f"{name}\texit {rc}\t{secs} s\n")
    print(open(os.path.join(OUT, "summary.txt")).read())


if __name__ == "__main__":
    sys.exit(main())
