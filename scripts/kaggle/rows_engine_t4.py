"""Our engine on a T4 before and after packet ROWS-CUDA, and mlx-lm (evidence/kaggle/rows-engine-t4/PREREG.txt).

Provenance: written in this repository, 2026-12-28. Consumer: a private Kaggle script kernel (GPU T4, internet on). It takes
its setup from kaggle0.py of BEFORE, its engines from the tests `step_stream` and `draft_stream` of crates/om-drive and from
scripts/bench. A commit that is not on GitHub yet travels in the launcher as its difference from BEFORE; the run stops unless
native/ is then the tree named here.

    python3 rows_engine_t4.py pack > one.py       the launcher, from a checkout that has the commits; without it, once they are on GitHub
    python3 -I -B rows_engine_t4.py read FOLDER   the table and the lines R2 to R5, from what the run kept
"""
import base64
import json
import pathlib
import re
import statistics
import subprocess
import sys
import zlib

BEFORE = "b32f78227241df0950e9aac28454925e2f332e4791f62d01799c7fcba77aa547"
TREES = {"before": "f6c92b98e9699900288d49c5ec5a083d9ce392db184fa4dc96a909d8a54fa7a0", "kernels": "484390616e32bc3150a16a74556dd728bc862ac8f1b2c7513384e7eb29272b64", "after": "485f6525af04d0375520bd50085fb5beff99a1e768ebcd599154a59ab3da58ed"}  # of native/
COMMITS = {"kernels": "794cf0c99c5c11981e348ab54e28f4f2642dd26a4e2b5d936ec2f62aef2a90fb", "after": "28c48d43e95e5c4379cb91f08daa2d3dfdb861f9179ba3467bf1bda0ec679575"}
RAW = "https://raw.githubusercontent.com/sbarteau2022/atoma-engineering-lab/"
STREAMS, ROUNDS, BYTES, SWAY = (1, 4, 8), 3, 2000, 1.15
ENGINES = ("before", "kernels", "after", "mlxlm")


def read(folder):
    for label in ("8bit", "4bit"):
        times, texts = {}, {}
        for path in sorted(pathlib.Path(folder).glob(f"{label}-*.jsonl")):
            engine, turn = re.fullmatch(rf"{label}-(\w+)-r(\d+)", path.stem).groups()
            runs = {}
            for line in path.read_text().splitlines():
                row = json.loads(line)
                runs.setdefault(int(row["label"]), []).append(row)
            for n, rows in runs.items():
                assert len(rows) == n, (path.name, n, len(rows))
                # While all n run: from the last stream's first token to the first stream's last.
                start, end = max(r["chunk_ns"][0] for r in rows), min(r["chunk_ns"][-1] for r in rows)
                at = [t for t in rows[0]["chunk_ns"] if start <= t <= end]
                times.setdefault((engine, n), {})[int(turn)] = statistics.median(b - a for a, b in zip(at, at[1:])) / 1e6
                for r in rows:
                    texts.setdefault((engine, r["stream"]), set()).add(r["text"])
        t = {key: statistics.median(got.values()) for key, got in times.items()}
        print(f"\n{label}: ms between tokens of one stream, the middle round (each round), tokens a second in all")
        for engine in ENGINES:
            for n in STREAMS:
                got = times[engine, n]
                print(f"  {engine:8}{n} streams  {t[engine, n]:7.2f}  ({' '.join(f'{got[r]:.2f}' for r in sorted(got))})"
                      f"  {1000 * n / t[engine, n]:7.1f}")
        split = {e: sorted(s for (of, s), kinds in texts.items() if of == e and len(kinds) > 1) for e in ENGINES}
        for engine in ENGINES:
            print(f"  {engine:8}streams whose tokens change with the width or the round: {split[engine] or 'none'}")
        moved = sum(texts["before", s] != texts["after", s] for s in range(max(STREAMS)))
        print(f"  streams whose tokens differ between before and after: {moved} of {max(STREAMS)}")

        def ratio(a, b, n):
            return statistics.median(times[a, n][r] / times[b, n][r] for r in times[a, n].keys() & times[b, n].keys())

        def line(name, holds, text, *of):
            swayed = [f"{e} at {n}" for e, n in of if max(times[e, n].values()) / min(times[e, n].values()) > SWAY]
            verdict = f"NOT JUDGED, {', '.join(swayed)} swayed" if swayed else "HOLDS" if holds else "FAILS"
            print(f"{name} {label} {verdict}: {text}")

        line("R1", not split["after"], "every stream has the same tokens alone, among 4 and among 8, in every round")
        one, four, eight = (ratio("after", "before", n) for n in STREAMS)
        line("R2", one <= 1, f"one stream, after over before at most 1.00: {one:.3f}", ("before", 1), ("after", 1))
        line("R3", four <= 0.7 and eight <= 0.5, f"4 streams at most 0.70: {four:.3f}; 8 streams at most 0.50: {eight:.3f}",
             ("before", 4), ("after", 4), ("before", 8), ("after", 8))
        lm = ratio("after", "mlxlm", 4)
        line("R4", lm <= 1, f"4 streams, after over mlx-lm at most 1.00: {lm:.3f}", ("after", 4), ("mlxlm", 4))
        gain = [ratio("after", "kernels", n) for n in STREAMS]
        line("R5", max(gain) <= 1.02 and gain[0] < 1,
             "one launch for the products of one input, over a launch each, at 1, 4 and 8 streams: "
             + " ".join(f"{g:.3f}" for g in gain), ("kernels", 1), ("after", 1))


def git(*args, **how):
    return subprocess.run(["git", *args], check=True, capture_output=True, **how).stdout


def pack():
    me = pathlib.Path(__file__).resolve()
    diffs = {}
    for name, commit in COMMITS.items():
        assert git("rev-parse", f"{commit}:native").decode().strip() == TREES[name], name
        diffs[name] = base64.b85encode(zlib.compress(git("diff", "--binary", BEFORE, commit, "--", "native"), 9)).decode()
    print(f"DIFFS = {diffs!r}\nME_TEXT = {me.read_text()!r}\nexec(compile(ME_TEXT, 'rows_engine_t4.py', 'exec'))")


def job():
    import os
    import urllib.request
    os.environ.update(KAGGLE0_MODE="res", KAGGLE0_REF="claude/project-thread-0oow7h")
    here = {"__name__": "kaggle0"}
    exec(compile(urllib.request.urlopen(f"{RAW}{BEFORE}/scripts/kaggle/kaggle0.py").read(), "kaggle0.py", "exec"), here)

    def engines(lab, env):
        step, work, out = here["step"], here["WORK"], here["OUT"]
        me, more, kept, bins = f"{work}/rows_engine_t4.py", f"{work}/pylib-lm", f"{out}/runs", f"{work}/bins"
        for folder in (kept, bins):
            os.makedirs(folder, exist_ok=True)
        open(me, "w").write(globals().get("ME_TEXT") or open(__file__).read())
        env = dict(env, LD_LIBRARY_PATH=f"{env['OM_MLX_ROOT']}/lib:{env.get('LD_LIBRARY_PATH', '')}")
        lm = dict(env, PYTHONPATH=f"{env['PYTHONPATH']}:{more}", RT_SHARE="none")

        def show(name, lines=60):
            print(f"[rows] ==== {name}\n" + "".join(open(f"{out}/{name}.log").readlines()[-lines:]), flush=True)

        step("3-mlx-lm", f"python3 -m pip install --quiet --target {more} mlx-lm==0.32.2", env)
        drive = "cargo test --release -p om-drive --features om-drive/mlx --test mlx_residency"
        for name, tree in TREES.items():
            put = f"git checkout --quiet {COMMITS[name]} -- native && " if name in COMMITS else ""
            if name in COMMITS and "DIFFS" in globals():
                open(f"{work}/{name}.diff", "wb").write(zlib.decompress(base64.b85decode(DIFFS[name])))
                put = f"git apply --index {work}/{name}.diff && "
            built = (f"cd {lab} && git reset --quiet --hard {BEFORE} && git clean -fdq native && {put}"
                     f'test "$(git write-tree --prefix=native/)" = {tree} && {drive} --no-run --message-format=json '
                     f"> {work}/{name}.json && cp \"$(python3 -I -c 'import json, sys; print([m[\"executable\"] for m in "
                     f"map(json.loads, open(sys.argv[1])) if m.get(\"executable\")][-1])' {work}/{name}.json)\" {bins}/{name}")
            if not step(f"4-build-{name}", built, env):
                return here["finish"](lab)
        # The checkout is `after` from here on.
        step("5-suite", f"cd {lab} && native/rt/tests/run_tests.sh test_mlx_cuda_rows", env)
        show("5-suite")
        step("5-states", f"cd {lab} && cargo test --release -p om-core --features om-core/mlx --test mlx_real_model residency "
             "-- --nocapture --test-threads=1", env)
        show("5-states")
        step("5-lanes", f"cd {lab}/crates/om-drive && {bins}/after _lane_ record_is_the_same --nocapture --test-threads=1", env)
        show("5-lanes")
        bench = f"python3 {lab}/scripts/bench/rows_share_inproc.py"
        for label in here["CHECKPOINTS"]:
            model, ids = f"{work}/models/{label}", f"{work}/ids-{label}"
            step(f"6-prompts-{label}", f"{bench} --prompts {model} {lab}/ONE_MIND.md {BYTES} {max(STREAMS)} > {ids}", lm)
            for r in range(ROUNDS):
                for engine in ENGINES[r:] + ENGINES[:r]:
                    # mlx-lm at 8 streams takes over a minute a time (evidence/kaggle/width-t4): once.
                    streams = STREAMS if engine != "mlxlm" or r == 0 else STREAMS[:2]
                    e = dict(lm if engine == "mlxlm" else env, OM_STEP_PROMPTS=ids, OM_STEP_MODEL=model,
                             OM_STEP_STREAMS=" ".join(map(str, streams)))
                    cmd = (f"{bench} {model} {ids}" if engine == "mlxlm"
                           else f"{bins}/{engine} step_stream --ignored --nocapture --test-threads=1")
                    step(f"6-{label}-{engine}-r{r}", f"set -o pipefail; {{ {cmd}; }} | grep chunk_ns > {kept}/{label}-{engine}-r{r}.jsonl", e)
        step("7-table", f"python3 -I {me} read {kept}", env)
        show("7-table", 200)
        # draft_on_m1.sh starts Python with -I, which would not see the folders pip filled.
        with open(f"{work}/py", "w") as f:
            f.write('#!/bin/sh\n[ "$1" != -I ] || shift\nexec python3 "$@"\n')
        os.chmod(f"{work}/py", 0o755)
        for label in here["CHECKPOINTS"]:
            step(f"8-drafts-{label}", f"cd {lab} && scripts/bench/draft_on_m1.sh {label} {out}/drafts-{label}",
                 dict(lm, PY=f"{work}/py", MODEL=f"{work}/models/{label}"))
            show(f"8-drafts-{label}", 200)
        step("9-pack", f"cd {out} && tar cJf runs.tar.xz runs drafts-* && rm -r runs drafts-* && sha256sum runs.tar.xz", env)
        show("9-pack")
        return here["finish"](lab)

    here["packet_res"] = engines
    here["main"]()


if __name__ == "__main__":
    if sys.argv[1:2] == ["read"]:
        read(sys.argv[2])
    elif sys.argv[1:2] == ["pack"]:
        pack()
    else:
        job()
