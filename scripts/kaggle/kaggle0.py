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

With KAGGLE0_MODE=mlx3 step 4 is replaced by PR-MLX-3 judged on this GPU (ONE_MIND §8.4.24, PORT-1): mlx-lm
0.32.2's reference on run A's ids (sandbox/mlx-executor/parity/reference.py mlx3), the judge on A, B and the
reference, the two-checkpoint verdict, and the recurrent kernel's known answer on this device (parity history,
twice). That is the evidence a CUDA row needs before om-server serves on CUDA.

With KAGGLE0_MODE=res steps 3 and 4 are replaced by packet RES (§8.4.25): its bit-equality tests, then the step
times with it off and on. Those times compare our own arms on one T4; they are not a result against another server.
With KAGGLE0_MODE=sway they are replaced by the exploratory width sweep of PR-AI-1 (om-drive's `width_sway`): how far
throughput moves with the scheduler's width, against width 4 on the same T4. No margin, no verdict.
With KAGGLE0_MODE=math steps 3 and 4 are replaced by the math kernels on CUDA (ONE_MIND §8.4.24, "Same tokens on
any device"): native/rt/tests/run_tests.sh built with OM_MLX_DEVICE=cuda runs the pinned, exact and fixed-point kernels through
rt_mlx_kernel.h (mx::fast::cuda_kernel) and checks them bit for bit against the C++ twin. No weights are needed.
With KAGGLE0_MODE=rowops they are replaced by row_ops.py: which MLX operation gives a row other bits in a batch than
alone (run 2 of packet RES found that a pass of several sequences does on this GPU). It also installs mlx-lm.
With KAGGLE0_MODE=torus they are replaced by packet TORUS-FROZEN (§8.4.32): toroidal attention and TPPE on the
frozen 8-bit checkpoint, in mlx-lm. Its numbers are token agreement and loss, never a speed.
With KAGGLE0_MODE=share they are packet RES's steps, then probe SHARE (§8.4.28) with both servers' engines in process:
where a decode step's time goes, part by part, ours against mlx-lm on this GPU, at 1 and 4 streams.
With KAGGLE0_MODE=fixed steps 3 and 4 are the 13 PR-MLX-3 cases in fixed-point math (`parity fixed`, packet FX-5a,
"same output on every device"): both checkpoints, twice (A and B), on this GPU through the FX kernels. The files
name no device, so the thread compares them byte for byte with the cloud CPU's run of the same commit.
With KAGGLE0_MODE=fxacc step 4 is PR-FX-ACC-1 part B (ONE_MIND 3.4.5.5): mlx-lm's float32 pass over each case and
the fixed run's ids (evidence/cloud/fixed), and gate 3 of PR-MLX-3 on the fixed tokens. No build of ours.
A launcher sets a variable by putting `import os; os.environ["KAGGLE0_MODE"] = "res"` above this file's text (the
`KAGGLE0_REF` line is read the same way).

Not yet in this notebook (ONE_MIND §8.4.24): om-server with the regulator under an om-loop harness run needs
PORT-1 (accelerator record and kernel-set key off Metal); until then attach refuses with hole Accel01. Our custom
kernels (paged SDPA, qmv_rows, torus) are Metal only and are not exercised here.
"""
import hashlib
import os
import subprocess
import sys
import time

REPO = "https://github.com/sbarteau2022/Atoma-Engineering-Lab.git"
REF = os.environ.get("KAGGLE0_REF", "claude/project-thread-xk6xsc")
MODE = os.environ.get("KAGGLE0_MODE", "parity")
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
    if rc != 0:
        # The console log is the one output Kaggle reliably hands back (run 1: the output listing answered 429
        # for hours), so a failed step's tail goes there too.
        with open(log) as f:
            tail = f.read().splitlines()[-40:]
        print(f"[kaggle0] {name}: last lines of {log}:\n" + "\n".join(tail), flush=True)
    return rc == 0


def need(*names):
    """True when every named step ran and passed; else records why this one is skipped."""
    bad = [n for n, rc, _ in status if n in names and rc != 0]
    missing = [n for n in names if n not in [s[0] for s in status]]
    return not bad and not missing


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(WORK, exist_ok=True)
    env = dict(os.environ)
    env["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + env["PATH"]

    step("0-machine", "nvidia-smi; ldd --version | head -1; nproc; free -g; python3 --version; lscpu", env)
    step("1-rust", "curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal && ~/.cargo/bin/rustc -V", env)
    # MLX's CUDA kernels are compiled at run time by NVRTC. MLX 0.32.5 (backend/cuda/jit_module.cpp,
    # include_path_args) takes the CUDA headers from <site-packages>/nvidia/cuda_runtime/include next to
    # libmlx, and only without them from CUDA_HOME/CUDA_PATH or /usr/local/cuda. mlx-cuda-12 does not
    # depend on the runtime wheel, so run 2 fell through to Kaggle's /usr/local/cuda, which is CUDA 13,
    # and NVRTC 12.9 failed on its cuda_fp8.hpp. The CUDA 12.9 runtime wheel ships those headers.
    # MLX goes into its own --target directory with the image's pip: no venv (run 1's `python3 -m venv` died in
    # 0 s, most likely no ensurepip on Kaggle's image). PY runs Python with that directory first on the path.
    pylib = f"{WORK}/pylib"
    env["PYTHONPATH"] = pylib
    py = "python3"
    step("1-mlx", f"set -x; python3 --version; python3 -m pip --version; "
         f"python3 -m pip install --quiet --target {pylib} 'mlx[cuda12]==0.32.5' "
         f"'nvidia-cuda-runtime-cu12==12.9.*' huggingface_hub && "
         f"ls {pylib}/nvidia/cuda_runtime/include/cuda_fp8.hpp && "
         f"python3 -c 'import mlx.core as mx; print(mx.__version__, mx.default_device(), mx.is_available(mx.gpu))'",
         env)
    root = subprocess.run([py, "-c", "import mlx.core, os; print(os.path.dirname(mlx.core.__file__))"],
                          capture_output=True, text=True, env=env).stdout.strip()
    print(f"[kaggle0] OM_MLX_ROOT={root!r}", flush=True)
    if not need("1-mlx", "1-rust") or not root:
        print("[kaggle0] stopping: Rust or MLX is not installed, and every later step needs both", flush=True)
        return finish("(not cloned)")
    env.update(OM_MLX_ROOT=root, OM_MLX_DEVICE="cuda", OM_MLX_VERSION="0.32.5",
               CARGO_TARGET_DIR=f"{WORK}/target")

    lab = f"{WORK}/lab"
    step("2-clone", f"git clone --quiet --branch {REF} {REPO} {lab} && git -C {lab} rev-parse HEAD", env)
    if MODE == "math":
        return math_kernels(lab, env)
    for label, (repo, _) in CHECKPOINTS.items():
        step(f"2-weights-{label}", f"{py} -c \"from huggingface_hub import snapshot_download; "
             f"print(snapshot_download('{repo}', local_dir='{WORK}/models/{label}'))\"", env)
        env[f"OM_MLX_MODEL_{label.upper()}"] = f"{WORK}/models/{label}"

    if MODE == "res":
        return packet_res(lab, env)
    if MODE == "sway":
        return sway(lab, env)
    if MODE == "share":
        return share(lab, env)
    if MODE == "rowops":
        return row_ops(lab, env)
    if MODE == "torus":
        return torus_frozen(lab, env)
    if MODE == "fixed":
        return fixed_parity(lab, env)
    if MODE == "fxacc":
        return fx_accuracy(lab, env)
    parity = f"{lab}/sandbox/mlx-executor/parity"
    if not step("3-build-parity", f"cd {parity} && cargo build --release", env):
        print("[kaggle0] stopping: the parity runner did not build", flush=True)
        return finish(lab)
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

    if MODE == "mlx3":
        return judge_mlx3(lab, binary, env)
    step("4-tests", f"cd {lab} && cargo test --no-fail-fast -p om-engine-sys -p om-core -p om-drive "
         f"--features om-engine-sys/mlx,om-core/mlx,om-drive/mlx -- --test-threads=1", env)
    # The results themselves, into the console log as well (see `step`).
    for label in CHECKPOINTS:
        for name in (f"3-compare-{label}.log", f"{label}-ours-A.txt"):
            path = os.path.join(OUT, name)
            if os.path.exists(path):
                print(f"[kaggle0] ==== {name}\n" + open(path).read(), flush=True)
    tests = os.path.join(OUT, "4-tests.log")
    if os.path.exists(tests):
        lines = [l for l in open(tests) if "test result" in l or "FAILED" in l or "panicked" in l]
        print("[kaggle0] ==== 4-tests summary\n" + "".join(lines[-80:]), flush=True)
    return finish(lab)


def judge_mlx3(lab, binary, env):
    """PR-MLX-3 on this device: mlx-lm's reference on A's ids, the judge, the verdict, the known answer."""
    # The reference imports mlx and mlx_lm from the --target directory, so it runs without -I (isolated mode
    # ignores PYTHONPATH; v1's reference steps died on `import mlx`). The judge needs only the standard library.
    pylib = env["PYTHONPATH"]
    step("4-mlx-lm", f"python3 -m pip install --quiet --target {pylib} 'mlx-lm==0.32.2' 'mlx[cuda12]==0.32.5' "
         f"&& python3 -c 'import mlx_lm, mlx.core as mx; print(mx.__version__, mx.default_device())'", env)
    judgements = []
    for label, (_, digest) in CHECKPOINTS.items():
        runs, ref = f"{WORK}/runs/{label}", f"{WORK}/runs/{label}/ref"
        step(f"4-ref-{label}", f"mkdir -p {ref} && cd {lab} && python3 -B sandbox/mlx-executor/parity/reference.py "
             f"mlx3 {WORK}/models/{label} evidence/m1/mlx3/cases-mlx3.txt {runs}/A {ref} {label} && "
             f"cp {ref}/{label}-reference3.txt {OUT}/", env)
        out = f"{OUT}/{label}-judgement.txt"
        judgements.append(out)
        step(f"4-judge-{label}", f"cd {lab} && python3 -I -B scripts/verify/pr_mlx3_judge.py judge "
             f"evidence/m1/mlx3/cases-mlx3.txt {ref}/{label}-reference3.txt {ref} {runs}/A {runs}/B {label} {out}", env)
        # The recurrent kernel's known answer (H-KERNEL-PIN-01) on this device, twice: om-server pins it per device.
        ids = f"{WORK}/one-token.u32"
        with open(ids, "wb") as f:
            f.write((248045).to_bytes(4, "little"))
        for n in (1, 2):
            step(f"4-answer-{label}-{n}", f"cd {lab} && {binary} history {WORK}/models/{label} {digest} gather-sdpa "
                 f"vision_tower. {ids}:4 | head -1 | tee {OUT}/{label}-kernel-answer-{n}.txt", env)
    step("4-verdict", f"set -o pipefail; cd {lab} && python3 -I -B scripts/verify/pr_mlx3_judge.py verdict {' '.join(judgements)} "
         f"| tee {OUT}/verdict.txt", env)
    for name in ["4-verdict.log"] + [f"{l}-kernel-answer-{n}.txt" for l in CHECKPOINTS for n in (1, 2)] + \
            [f"4-judge-{l}.log" for l in CHECKPOINTS]:
        path = os.path.join(OUT, name)
        if os.path.exists(path):
            print(f"[kaggle0] ==== {name}\n" + open(path).read()[-6000:], flush=True)
    return finish(lab)


def math_kernels(lab, env):
    """The pinned, exact and fixed-point kernels on this GPU against the C++ twin, bit for bit, then the twins' own
    suites. test_mlx_fx_step is the whole fixed-point served step (packet FX-5a) on this GPU against the host twins."""
    for name, tests in (("4-math-cuda", "test_mlx_pmath test_mlx_exact_qmv test_mlx_fx_qmv test_mlx_fx_ops "
                         "test_mlx_fx_attn test_mlx_fx_gdn test_mlx_fx_step"),
                        ("4-math-twin", "test_pmath test_exact_qmv test_fx test_fx_qmv test_fx_kernels test_fx_ops "
                         "test_fx_attn test_fx_gdn")):
        step(name, f"cd {lab} && native/rt/tests/run_tests.sh {tests}", env)
        with open(os.path.join(OUT, name + ".log")) as f:
            print(f"[kaggle0] ==== {name}\n" + "".join(f.readlines()[-80:]), flush=True)
    return finish(lab)


def packet_res(lab, env):
    """Packet RES on this GPU: the same bits with it off and on, then the step times of each arm."""
    res_steps(lab, env)
    return finish(lab)


def res_steps(lab, env):
    core = "cargo test --release -p om-core --features om-core/mlx --test mlx_real_model"
    drive = "cargo test --release -p om-drive --features om-drive/mlx --test mlx_residency"
    tail = "-- --nocapture --test-threads=1"
    for name, cmd in (("4-res-states", f"{core} residency {tail}"),
                      ("4-res-records", f"{drive} {tail}"),
                      ("5-res-times", f"{drive} step_rate {tail} --ignored")):
        step(name, f"cd {lab} && {cmd}", env)
        with open(os.path.join(OUT, name + ".log")) as f:
            print(f"[kaggle0] ==== {name}\n" + "".join(f.readlines()[-60:]), flush=True)


def share(lab, env):
    """Probe SHARE without the servers: each part of a decode step computed twice, in our engine and in mlx-lm's."""
    res_steps(lab, env)  # the tree without the probe's patch: its bits and its step times
    more, bench = f"{WORK}/pylib-lm", f"{lab}/scripts/bench"
    lm = dict(env, PYTHONPATH=f"{env['PYTHONPATH']}:{more}")
    step("6-mlx-lm", f"python3 -m pip install --quiet --target {more} mlx-lm==0.32.2", env)
    step("6-text", f"git -C {lab} show 651cb11:ONE_MIND.md > {WORK}/text", env)
    probe = "cargo test --release -p om-drive --features om-drive/mlx --test mlx_residency"
    step("6-build", f"cd {lab} && git apply scripts/bench/rows_share.patch && {probe} --no-run", env)
    parts = ["none", "matrices", "head", "attention", "recurrence", "rotation", "convolution", "all"]
    for label in CHECKPOINTS:
        d, model = f"{OUT}/share-{label}", f"{WORK}/models/{label}"
        ids = f"{WORK}/prompts-{label}"
        step(f"6-prompts-{label}", f"mkdir -p {d} && python3 {bench}/rows_share_inproc.py --prompts {model} "
             f"{WORK}/text 4000 4 > {ids}", lm)
        for repeat, order in ((1, parts), (2, parts[::-1])):
            for part in order:
                for engine, run, e in (
                        ("ours", f"cd {lab} && {probe} step_stream -- --ignored --nocapture --test-threads=1",
                         dict(env, OM_STEP_PROMPTS=ids, OM_STEP_MODEL=model)),
                        ("mlxlm", f"python3 {bench}/rows_share_inproc.py {model} {ids}", lm)):
                    name = f"{label}-{engine}-r{repeat}-{part}"
                    ok = step(f"6-{name}", f"set -o pipefail; {run} 2> {d}/{name}.stderr | grep status > {d}/{name}.jsonl"
                              f" && grep 'RT_SHARE part={part} ' {d}/{name}.stderr", dict(e, RT_SHARE=part))
                    if not ok:  # run 1 spent an hour of GPU time on one engine alone: a split needs both
                        print("[kaggle0] SHARE stops: a split needs every part of both engines\n"
                              + open(f"{d}/{name}.stderr").read()[-3000:], flush=True)
                        return finish(lab)
        step(f"7-share-{label}", f"python3 -I {bench}/rows_share.py {d}", env)
        with open(os.path.join(OUT, f"7-share-{label}.log")) as f:
            print(f"[kaggle0] ==== share {label}\n" + f.read(), flush=True)
    return finish(lab)


def sway(lab, env):
    """PR-AI-1, exploratory: throughput by scheduler width on this GPU."""
    name = "4-sway"
    step(name, f"cd {lab} && cargo test --release -p om-drive --features om-drive/mlx --test mlx_residency "
         f"width_sway -- --nocapture --test-threads=1 --ignored", env)
    with open(os.path.join(OUT, name + ".log")) as f:
        print(f"[kaggle0] ==== {name}\n" + "".join(f.readlines()[-60:]), flush=True)
    return finish(lab)


def row_ops(lab, env):
    """Each MLX operation a pass of several sequences shares between its rows, against the row alone."""
    more = f"{WORK}/pylib-lm"
    env["PYTHONPATH"] = f"{env['PYTHONPATH']}:{more}"
    step("1-mlx-lm", f"python3 -m pip install --quiet --target {more} mlx-lm==0.32.2", env)
    text = f"{WORK}/passages.txt"
    step("3-text", f"git -C {lab} show 651cb11:ONE_MIND.md > {text}", env)
    for label in CHECKPOINTS:
        step(f"4-rowops-{label}", f"python3 {lab}/scripts/kaggle/row_ops.py {WORK}/models/{label} {text}", env)
        with open(os.path.join(OUT, f"4-rowops-{label}.log")) as f:
            print(f"[kaggle0] ==== {label}\n" + f.read()[-6000:], flush=True)
    return finish(lab)


def torus_frozen(lab, env):
    """Packet TORUS-FROZEN: scripts/verify/frozen_attn.py and tppe_swap.py with the real weights on this GPU."""
    more = f"{WORK}/pylib-lm"
    env["PYTHONPATH"] = f"{env['PYTHONPATH']}:{more}"
    step("1-mlx-lm", f"python3 -m pip install --quiet --target {more} mlx-lm==0.32.2", env)
    # The texts are read at one commit, so a later edit of a file cannot change what was measured.
    pin = "eddd0bc5ae0d883c40f6cdbbd6047321ad0c4928a72ab270ea5758f143c94da7"
    files = ("ONE_MIND.md", "crates/om-ir/src/harness_loop.rs", "evidence/m1/inf1/sitting/raw.jsonl")
    texts = [f"{WORK}/texts/{f.split('/')[-1]}" for f in files]
    step("3-texts", f"mkdir -p {WORK}/texts && " + " && ".join(
        f"git -C {lab} show {pin}:{f} > {t}" for f, t in zip(files, texts)) + f" && sha256sum {' '.join(texts)}", env)
    fa, all_texts = f"python3 {lab}/scripts/verify/frozen_attn.py", " ".join(texts)
    eight, four = f"{WORK}/models/8bit", f"{WORK}/models/4bit"
    # The file's own checks on this GPU first: an operation MLX's CUDA backend lacks or computes otherwise shows here.
    step("3-self-test", f"{fa} --self-test --device gpu", env, timeout=900)
    # TPPE at the lengths its predictions were written for, then at 4096 tokens with a 1536-token passage given twice.
    for name, lengths, limit in (("4-tppe", "", 600), ("4-tppe4096", "TPPE_WINDOW=4096 TPPE_COPY=1536 ", 1800)):
        for arm in ("rope", "rope_f", "tppe", "tppe_a", "none"):
            step(f"{name}-{arm}", f"{lengths}TPPE_TOP_OUT={OUT}/{name}-{arm}.top.jsonl "
                 f"python3 {lab}/scripts/verify/tppe_swap.py {eight} {arm} {all_texts}", env, timeout=limit)
    # The last step has no mlx-lm reference pass: mlx-lm's attention holds every row at once, 4.3 GB a matrix there.
    runs = (("5-frozen-1024", eight, 1024, 16, "small", 2400, ""), ("5-probe-1024-4bit", four, 1024, 16, "probe", 600, ""),
            ("6-frozen-4096", eight, 4096, 64, "small", 5400, ""),
            ("7-probe-16384", eight, 16384, 64, "probe", 2400, " --no-reference"))
    for name, model, tokens, page, preset, limit, more_args in runs:
        step(name, f"{fa} --model {model} --device gpu --tokens {tokens} --page {page} --preset {preset}{more_args} "
             f"--out {OUT}/{name}.jsonl {all_texts}", env, timeout=limit)
    for name in ["3-self-test"] + [s[0] for s in status if s[0].startswith(("4-tppe", "5-", "6-", "7-"))]:
        with open(os.path.join(OUT, name + ".log")) as f:
            print(f"[kaggle0] ==== {name}\n" + f.read()[-12000:], flush=True)
    return finish(lab)


def fixed_parity(lab, env):
    """The 13 cases in `--math fixed` on this GPU, A and B per checkpoint; each file printed to the console log
    in full (the output listing is rate-limited), with its SHA-256."""
    parity = f"{lab}/sandbox/mlx-executor/parity"
    if not step("3-build-parity", f"cd {parity} && cargo build --release", env):
        print("[kaggle0] stopping: the parity runner did not build", flush=True)
        return finish(lab)
    binary = f"{WORK}/target/release/sandbox-mlx-executor-parity"
    commit = subprocess.run(["git", "-C", lab, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    # Both checkpoints' run A first, so the cross-device comparison exists even if the run is stopped before B.
    # Each case line gets a UTC time stamp: the T4's fixed-point step time is not measured yet.
    for run in ("A", "B"):
        for label, (_, digest) in CHECKPOINTS.items():
            out = f"{OUT}/{label}-fixed-{run}.txt"
            step(f"3-fixed-{label}-{run}",
                 f"cd {lab} && {binary} fixed {WORK}/models/{label} {digest} evidence/m1/mlx3/cases-mlx3.txt "
                 f"{out} {commit} vision_tower. 2>&1 | while IFS= read -r l; do echo \"$(date -u +%H:%M:%S) $l\"; done; "
                 f"exit ${{PIPESTATUS[0]}}", env)
    for label in CHECKPOINTS:
        step(f"3-fixed-replay-{label}",
             f"cmp {OUT}/{label}-fixed-A.txt {OUT}/{label}-fixed-B.txt && echo identical", env)
    for label in CHECKPOINTS:
        for run in ("A", "B"):
            path = os.path.join(OUT, f"{label}-fixed-{run}.txt")
            if os.path.exists(path):
                data = open(path, "rb").read()
                print(f"[kaggle0] ==== {label}-fixed-{run}.txt sha256 {hashlib.sha256(data).hexdigest()}\n"
                      + data.decode(errors="replace"), flush=True)
    return finish(lab)


def fx_accuracy(lab, env):
    """PR-FX-ACC-1 part B (ONE_MIND section 3.4.5.5): mlx-lm's float32 pass and its two bf16 computations over each
    PR-MLX-3 case followed by the ids the fixed-point run chose (the committed cloud CPU files, which equal the T4's
    byte for byte), then gate 3 of PR-MLX-3 on the fixed run's 33 tokens. Needs no build of ours."""
    pylib = env["PYTHONPATH"]
    step("4-mlx-lm", f"python3 -m pip install --quiet --target {pylib} 'mlx-lm==0.32.2' 'mlx[cuda12]==0.32.5' "
         f"&& python3 -c 'import mlx_lm, mlx.core as mx; print(mx.__version__, mx.default_device())'", env)
    for label in CHECKPOINTS:
        fixed, ours, ref = (f"{lab}/evidence/cloud/fixed/{label}-cpu-A.txt", f"{WORK}/fxacc/{label}/ours",
                            f"{WORK}/fxacc/{label}/ref")
        step(f"4-ours-{label}", f"cd {lab} && python3 -I -B scripts/fx/fx_acc_tokens.py ours {fixed} {label} {ours} "
             f"&& cp {ours}/{label}-ours.txt {OUT}/{label}-fixed-ours.txt", env)
        step(f"4-ref-{label}", f"mkdir -p {ref} && cd {lab} && python3 -B sandbox/mlx-executor/parity/reference.py "
             f"mlx3 {WORK}/models/{label} evidence/m1/mlx3/cases-mlx3.txt {ours} {ref} {label} && "
             f"cp {ref}/{label}-reference3.txt {OUT}/{label}-fixed-reference3.txt", env)
        step(f"4-judge-{label}", f"cd {lab} && python3 -I -B scripts/fx/fx_acc_tokens.py judge {fixed} "
             f"{ref}/{label}-reference3.txt {label} {OUT}/{label}-fxacc-report.txt", env)
    for label in CHECKPOINTS:
        path = os.path.join(OUT, f"{label}-fxacc-report.txt")
        if os.path.exists(path):
            print(f"[kaggle0] ==== {label}-fxacc-report.txt\n" + open(path).read()[-12000:], flush=True)
    return finish(lab)


def finish(lab):
    commit = "-"
    if os.path.isdir(lab):
        commit = subprocess.run(["git", "-C", lab, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    with open(os.path.join(OUT, "summary.txt"), "w") as f:
        f.write(f"KAGGLE-0 step 1, ref {REF}, commit {commit}\n")
        for name, rc, secs in status:
            f.write(f"{name}\texit {rc}\t{secs} s\n")
    print(open(os.path.join(OUT, "summary.txt")).read(), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
