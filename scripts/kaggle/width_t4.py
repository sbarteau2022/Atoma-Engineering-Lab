"""Our engine and mlx-lm at 1, 4 and 8 streams on a T4 (evidence/kaggle/width-t4/PREREG.txt).

Provenance: written in this repository, 2026-12-26. Consumer: a private Kaggle script kernel (GPU T4, internet on). It
takes its setup from kaggle0.py of the commit named below, its engines from the test `step_stream` of crates/om-drive and
from scripts/bench/rows_share_inproc.py.

    python3 width_t4.py                     the Kaggle run
    python3 -I -B width_t4.py read FOLDER   the table and the lines, from what the run kept
"""
import json
import pathlib
import re
import statistics
import sys

COMMIT = "2b38ca3e361a0df1f4da24005717e3195871a3072b4f33d15b9aa52e6cb9da2a"
RAW = "https://raw.githubusercontent.com/sbarteau2022/atoma-engineering-lab/"
WIDTHS, ROUNDS, BYTES = (4, 8), 3, 2000


def read(folder):
    for label in ("8bit", "4bit"):
        times, texts = {}, {}
        for path in sorted(pathlib.Path(folder).glob(f"{label}-*.jsonl")):
            engine = re.fullmatch(rf"{label}-(\w+)-w\d+-r\d+", path.stem)[1]
            runs = {}
            for line in path.read_text().splitlines():
                row = json.loads(line)
                runs.setdefault(int(row["label"]), []).append(row)
            for n, rows in runs.items():
                assert len(rows) == n, (path.name, n, len(rows))
                # While all n run: from the last stream's first token to the first stream's last.
                start, end = max(r["chunk_ns"][0] for r in rows), min(r["chunk_ns"][-1] for r in rows)
                at = [t for t in rows[0]["chunk_ns"] if start <= t <= end]
                times.setdefault((engine, n), []).append(statistics.median(b - a for a, b in zip(at, at[1:])) / 1e6)
                for r in rows:
                    texts.setdefault((engine, r["stream"]), set()).add(r["text"])
        print(f"{label}: ms between tokens of one stream (each run), tokens a second in all")
        t = {}
        for (engine, n), got in sorted(times.items()):
            t[engine, n] = statistics.median(got)
            print(f"  {engine:6} {n} streams  {t[engine, n]:7.2f}  ({' '.join(f'{v:.2f}' for v in got)})  "
                  f"{1000 * n / t[engine, n]:7.1f}")
        for engine in ("ours", "mlxlm"):
            print(f"  {engine:6} T(8)/T(4) = {t[engine, 8] / t[engine, 4]:.2f}")
            split = sorted(s for (e, s), kinds in texts.items() if e == engine and len(kinds) > 1)
            print(f"  {engine:6} streams whose tokens change with the width: {split or 'none'}")


def job():
    import os
    import urllib.request
    os.environ.update(KAGGLE0_MODE="res", KAGGLE0_REF="main")
    here = {"__name__": "kaggle0"}
    exec(compile(urllib.request.urlopen(f"{RAW}{COMMIT}/scripts/kaggle/kaggle0.py").read(), "kaggle0.py", "exec"), here)
    text = globals().get("ME_TEXT") or open(__file__).read()  # the launcher puts the text above this file

    def widths(lab, env):
        step, work, out = here["step"], here["WORK"], here["OUT"]
        me, more, kept = f"{work}/width_t4.py", f"{work}/pylib-lm", f"{out}/runs"
        open(me, "w").write(text)
        os.makedirs(kept, exist_ok=True)
        lm = dict(env, PYTHONPATH=f"{env['PYTHONPATH']}:{more}", RT_SHARE="none")
        step("3-pin", f"git -C {lab} checkout --quiet {COMMIT} && git -C {lab} rev-parse HEAD", env)
        step("3-mlx-lm", f"python3 -m pip install --quiet --target {more} mlx-lm==0.32.2", env)
        bench = f"python3 {lab}/scripts/bench/rows_share_inproc.py"
        probe = f"cd {lab} && cargo test --release -p om-drive --features om-drive/mlx --test mlx_residency"
        step("4-build", f"{probe} --no-run", env)
        for label in here["CHECKPOINTS"]:
            model = f"{work}/models/{label}"
            for n in WIDTHS:
                step(f"4-prompts-{label}-{n}", f"{bench} --prompts {model} {lab}/ONE_MIND.md {BYTES} {n} > {work}/ids-{label}-{n}", lm)
            arms = [(engine, n) for n in WIDTHS for engine in ("ours", "mlxlm")]
            for r in range(ROUNDS):
                for engine, n in arms[r:] + arms[:r]:
                    ids, name = f"{work}/ids-{label}-{n}", f"{label}-{engine}-w{n}-r{r}"
                    cmd, e = ((f"{probe} step_stream -- --ignored --nocapture --test-threads=1",
                               dict(env, OM_STEP_PROMPTS=ids, OM_STEP_MODEL=model)) if engine == "ours"
                              else (f"{bench} {model} {ids}", lm))
                    step(f"5-{name}", f"set -o pipefail; {{ {cmd}; }} | grep chunk_ns > {kept}/{name}.jsonl", e)
        step("6-table", f"python3 -I {me} read {kept}", env)
        print(open(f"{out}/6-table.log").read(), flush=True)
        return here["finish"](lab)

    here["packet_res"] = widths
    here["main"]()


if __name__ == "__main__":
    if sys.argv[1:2] == ["read"]:
        read(sys.argv[2])
    else:
        job()
