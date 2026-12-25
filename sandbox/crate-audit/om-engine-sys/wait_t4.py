"""How long the GPU has no work from us in a decode step, and what makes 8 rows slow (check S4 of the om-engine-sys
crate audit, evidence/crate-audit/om-engine-sys/PREREG.txt).

Provenance: written in this repository, 2026-12-24. Idea: arXiv 2603.22774. Consumer: a private Kaggle script kernel
(GPU T4, internet on). It takes its setup from scripts/kaggle/kaggle0.py of the commit named below.

    python3 wait_t4.py                       the Kaggle run
    python3 -I -B wait_t4.py read FILE..     the table from RT_PROFILE lines (what the run prints at its end)
    python3 wait_t4.py rows MODEL REPS       the row times alone
"""
import re
import statistics
import subprocess
import sys

COMMIT = "0d9f4d89"
RAW = "https://raw.githubusercontent.com/sbarteau2022/atoma-engineering-lab/"
PROMPT_TOKENS, STREAMS, ROUNDS = 512, 4, 3


def steps(path):
    """The decode steps of one run: (sequences, gap, exec, build, encode, ahead) of each."""
    passes = []
    for line in open(path, errors="replace"):
        at = line.find("RT_PROFILE ")
        if at < 0:
            continue
        kv = {k: float(v) for k, v in re.findall(r"(\w+)=(-?[\d.]+)", line[at:])}
        if " exec " not in line:
            passes.append(kv)
            continue
        n = int(kv["seqs"])
        rows = sum(int(p.get("rows_in_one_pass", 1)) for p in passes)
        if n and rows == n and all(p.get("L", 1) == 1 for p in passes) and kv["gap_ms"] >= 0:
            yield (n, kv["gap_ms"], kv["exec_ms"], sum(p["build_ms"] for p in passes),
                   sum(p["encode_ms"] for p in passes), any(p.get("ahead_hit", 0) for p in passes))
        passes = []


def table(paths):
    for path in paths:
        run = list(steps(path))
        for n in (1, STREAMS):
            of = [s for s in run if s[0] == n]
            if n == 1 and STREAMS in (s[0] for s in run):  # the lone stream runs first; the 4 may end one by one
                of = of[: next(i for i, s in enumerate(run) if s[0] > 1)]
            if not of:
                print(f"WAIT {path} streams={n} no decode steps")
                continue
            share = [100 * (g + b + e) / (g + x) for _, g, x, b, e, _ in of]
            med = lambda i: statistics.median(s[i] for s in of)
            print(f"WAIT {path} streams={n} steps={len(of)} share_pct={statistics.median(share):.2f} "
                  f"step_ms={statistics.median(s[1] + s[2] for s in of):.2f} gap_ms={med(1):.3f} build_ms={med(3):.3f} "
                  f"encode_ms={med(4):.3f} ahead_used={sum(s[5] for s in of)}", flush=True)


def rows(model_dir, reps):
    """Each kind of layer part, and each kind of whole layer, at 1 to 9 rows of one position."""
    import mlx.core as mx
    import mlx.nn as nn
    import time
    from mlx_lm import load

    model, _ = load(model_dir)
    print("ROWS mlx", mx.__version__, mx.default_device())
    seen = {}
    for name, m in model.named_modules():
        if isinstance(m, (nn.QuantizedLinear, nn.QuantizedEmbedding, nn.Conv1d, nn.RMSNorm)):
            seen.setdefault((type(m).__name__, tuple(m.weight.shape)), (name, m))

    def timed(f, x):
        mx.eval(x, f(x))
        out = []
        for _ in range(reps):
            t = time.perf_counter()
            mx.eval(f(x))
            out.append(1e3 * (time.perf_counter() - t))
        return statistics.median(out)

    def show(what, f, shape):
        ms = []
        for n in range(1, 10):
            mx.random.seed(n)
            ms.append(timed(f, mx.random.normal((n, *shape)).astype(mx.bfloat16)))
        print(f"ROWS {what}: " + " ".join(f"{v:.3f}" for v in ms) + f" | 8 over 4: {ms[7] / ms[3]:.1f}", flush=True)

    for (kind, shape), (name, m) in seen.items():
        if kind == "QuantizedLinear":
            show(f"{name} {shape}", m, (1, m.weight.shape[1] * 32 // m.bits))
        elif kind == "QuantizedEmbedding":
            show(f"{name} as head {shape}", m.as_linear, (1, m.dims))
        elif kind == "Conv1d":
            show(f"{name} {shape}", m, (m.weight.shape[1], m.weight.shape[0]))
        else:
            show(f"{name} {shape}", m, (1, shape[0]))
    whole = {}
    for name, m in model.named_modules():
        if type(m).__name__.endswith("DecoderLayer"):
            whole.setdefault(tuple(sorted(k for k, _ in m.children().items())), (name, m))
    for kind, (name, m) in whole.items():
        show(f"layer {name} {kind}", lambda x, m=m: m(x), (1, m.input_layernorm.weight.shape[0]))
    for n in range(1, 10):  # the whole model, one new token on an empty cache
        ids = mx.arange(n, dtype=mx.int32)[:, None] + 100
        print(f"ROWS model rows={n} ms={timed(lambda i: model(i), ids):.2f}", flush=True)


def job():
    import os
    import urllib.request
    os.environ.update(KAGGLE0_MODE="res", KAGGLE0_REF="main")
    here = {"__name__": "kaggle0"}
    exec(compile(urllib.request.urlopen(f"{RAW}{COMMIT}/scripts/kaggle/kaggle0.py").read(), "kaggle0.py", "exec"), here)
    here["CHECKPOINTS"].pop("4bit")
    me = f"{here['WORK']}/wait_t4.py"
    text = globals().get("ME_TEXT") or open(__file__).read()  # the launcher puts the text above this file

    def ours(lab, env):
        step, work, out = here["step"], here["WORK"], here["OUT"]
        open(me, "w").write(text)
        model, more = f"{work}/models/8bit", f"{work}/pylib-lm"
        lm = dict(env, PYTHONPATH=f"{env['PYTHONPATH']}:{more}")
        step("3-pin", f"git -C {lab} checkout --quiet {COMMIT} && git -C {lab} rev-parse HEAD", env)
        step("3-mlx-lm", f"python3 -m pip install --quiet --target {more} mlx-lm==0.32.2", env)
        step("3-prompts", f"cd {lab} && python3 scripts/bench/rows_share_inproc.py --prompts {model} ONE_MIND.md "
             f"{PROMPT_TOKENS} {STREAMS} > {work}/ids", lm)
        step("3-rows", f"python3 {me} rows {model} 30", lm)
        print(open(f"{out}/3-rows.log").read(), flush=True)
        step("4-knobs", knobs(lab), env)
        probe = f"cd {lab} && cargo test --release -p om-drive --features om-drive/mlx --test mlx_residency"
        step("4-build", f"{probe} --no-run", env)
        files = []
        for r in range(ROUNDS):
            for overlap in ("off", "on") if r % 2 == 0 else ("on", "off"):
                f = f"{out}/wait-{overlap}-r{r}"
                files.append(f)
                step(f"5-{overlap}-r{r}", f"{probe} step_stream -- --ignored --nocapture --test-threads=1 2> {f}",
                     dict(env, OM_STEP_PROMPTS=f"{work}/ids", OM_STEP_MODEL=model, OM_STEP_OVERLAP=overlap))
        step("6-table", f"python3 -I {me} read {' '.join(files)}", env)
        print(open(f"{out}/6-table.log").read(), flush=True)
        for f in files[:2]:
            print(f"==== {f}\n" + "".join([l for l in open(f, errors='replace') if "RT_PROFILE" in l][-6:]), flush=True)
        return here["finish"](lab)

    here["packet_res"] = ours
    here["main"]()


def knobs(lab):
    """The two settings the test does not take yet: the step profile on, and overlap by name."""
    f = f"{lab}/crates/om-drive/tests/mlx_residency.rs"
    return (f"set -e; sed -i 's/profile: false,/profile: true,/; "
            f"/^fn step_stream/,/^}}/s/(true, true)/(std::env::var(\"OM_STEP_OVERLAP\").unwrap() == \"on\", true)/' {f}; "
            f"git -C {lab} diff --stat; test $(git -C {lab} diff | grep -c '^+ ') = 2")


if __name__ == "__main__":
    if sys.argv[1:2] == ["read"]:
        table(sys.argv[2:])
    elif sys.argv[1:2] == ["rows"]:
        rows(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1:2] == ["knobs"]:
        sys.exit(subprocess.run(["bash", "-c", knobs(sys.argv[2])]).returncode)
    else:
        job()
