"""The paired writer benchmark of issue 348: runs the two arms by turns and writes the CSV scripts/bench/writer_gate.py scores.

  run   each pair is two fresh processes of crates/om-drive/tests/writer_stream.rs, base first in odd pairs and
        candidate first in even ones, at 4 and then 8 streams. Every process's own lines are kept as they came.
  read  the kept lines of one or both precisions to one CSV. Nothing is dropped. Refuses arms whose tokens or receipts
        differ (their times aside), a process that did not close its run, and fewer than 128 completions or full-width intervals.
  bound the ceiling: what each cell's throughput would be if the hand-over cost nothing.

Usage: python3 -IB scripts/bench/writer_pairs.py run --bits 4 --model DIR --base BIN --candidate BIN --out DIR
       python3 -IB scripts/bench/writer_pairs.py read OUT results.csv
       python3 -IB scripts/bench/writer_pairs.py bound OUT
The binaries are built by scripts/bench/writer_m1.sh. Provenance: written in this repository.
"""
import argparse
import os
import pathlib
import re
import shutil
import statistics
import subprocess
import sys

ARMS = ("base", "candidate")
HEADER = "bits,width,pair,arm,tokens_s,handoff_ms,gap_p99_ms,ttft_p99_ms,peak_bytes"


def fields(line):
    return dict(f.split("=", 1) for f in line.split() if "=" in f)


def one(binary, model, width, out, a):
    """One process. Its peak is the kernel's own count of it, not a sampled one."""
    work = out.with_suffix(".run")
    env = dict(os.environ, OM_WRITER_MODEL=str(model), OM_WRITER_RUN=str(work), OM_WRITER_WIDTH=str(width),
               OM_WRITER_COMPLETIONS=str(a.completions), OM_WRITER_PROMPT=str(a.prompt), OM_WRITER_NEW=str(a.new))
    env.pop("OM_WRITER_BOUNDARY", None)  # keep diagnostic work out of scored runs
    with open(out, "w", encoding="utf-8") as said:
        child = subprocess.Popen([binary, "--ignored", "--nocapture", "--test-threads=1"], env=env, stdout=said,
                                 stderr=subprocess.STDOUT, cwd="crates/om-drive")
        _, status, usage = os.wait4(child.pid, 0)
        child.returncode = os.waitstatus_to_exitcode(status)
        said.write(f"PEAK bytes={usage.ru_maxrss * (1 if sys.platform == 'darwin' else 1024)}\n")
    shutil.rmtree(work, ignore_errors=True)
    if child.returncode:
        raise SystemExit(f"{out} ended {child.returncode}:\n" + out.read_text(encoding="utf-8")[-2000:])


def run(a):
    binaries = {arm: str(pathlib.Path(getattr(a, arm)).resolve()) for arm in ARMS}
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for width in map(int, a.widths.split(",")):
        for pair in range(1, a.pairs + 1):
            for arm in ARMS if pair % 2 else ARMS[::-1]:
                one(binaries[arm], a.model.resolve(), width, out / f"b{a.bits}-w{width}-p{pair:02}-{arm}.txt", a)
            print(f"bits={a.bits} width={width} pair={pair} done", flush=True)


def p99(values):
    return sorted(values)[(len(values) - 1) * 99 // 100]


def cell(path, least):
    text = path.read_text(encoding="utf-8")
    line = {k: [fields(x) for x in text.splitlines() if x.startswith(k + " ")] for k in ("STEP", "TTFT", "DONE", "PEAK")}
    if len(line["DONE"]) != 1 or len(line["PEAK"]) != 1:
        raise SystemExit(f"{path}: not one closed run")
    done, width = line["DONE"][0], int(line["DONE"][0]["width"])
    steps, gaps, handoff = line["STEP"], [], []
    for i, s in enumerate(steps):
        if int(s["tokens"]) != width:
            continue
        handoff.append(int(s["handoff_ns"]))
        if i and steps[i - 1]["wave"] == s["wave"] and int(steps[i - 1]["tokens"]) == width:
            gaps.append(int(s["at_ns"]) - int(steps[i - 1]["at_ns"]))
    if min(len(gaps), int(done["completions"]), len(line["TTFT"])) < least:
        raise SystemExit(f"{path}: {len(gaps)} full-width intervals, {done['completions']} completions; need {least}")
    wall = int(done["wall_ns"])
    return {
        "row": (int(done["tokens"]) / wall * 1e9, statistics.mean(handoff) / 1e6, p99(gaps) / 1e6,
                p99([int(t["ns"]) for t in line["TTFT"]]) / 1e6, int(line["PEAK"][0]["bytes"])),
        "same": (done["tokens_sha256"], done["receipts_sha256"], done["receipts"], done["tokens"]),
        "handed": sum(int(s["handoff_ns"]) for s in steps) / wall,
    }


def cells(out, least):
    found = {}
    for path in sorted(out.rglob("b*-w*-p*-*.txt")):
        bits, width, pair, arm = re.fullmatch(r"b(\d)-w(\d)-p(\d+)-(\w+)", path.stem).groups()
        found[int(bits), int(width), int(pair), arm] = cell(path, least)
    return found


def read(a):
    found = cells(a.out, a.least)
    for bits, width in sorted({k[:2] for k in found}):
        said = {c["same"] for k, c in found.items() if k[:2] == (bits, width)}
        if len(said) != 1:
            raise SystemExit(f"{bits}-bit at {width}: the arms' tokens or receipts differ: {said}")
        print(f"{bits}-bit at {width}: every process gave the same tokens and the same receipts, times aside")
    with open(a.csv, "w", encoding="utf-8") as f:
        f.write(HEADER + "\n")
        for (bits, width, pair, arm), c in sorted(found.items()):
            f.write(",".join(map(str, (bits, width, pair, arm, *c["row"]))) + "\n")


def bound(a):
    found = cells(a.out, a.least)
    for bits, width in sorted({k[:2] for k in found}):
        share = statistics.median(c["handed"] for k, c in found.items() if k[:2] == (bits, width) and k[3] == "base")
        print(f"{bits}-bit at {width}: hand-over is {share:.3%} of the wall; without it throughput rises at most "
              f"{1 / (1 - share) - 1:.3%}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(required=True)
    r = s.add_parser("run")
    r.add_argument("--bits", choices=("4", "8"), required=True)
    for name in ("model", "base", "candidate", "out"):
        r.add_argument(f"--{name}", type=pathlib.Path, required=True)
    for name, value in (("pairs", 12), ("completions", 128), ("prompt", 64), ("new", 64)):
        r.add_argument(f"--{name}", type=int, default=value)
    r.add_argument("--widths", default="4,8")
    r.set_defaults(do=run)
    for name, do in (("read", read), ("bound", bound)):
        r = s.add_parser(name)
        r.add_argument("out", type=pathlib.Path)
        if name == "read":
            r.add_argument("csv")
        r.add_argument("--least", type=int, default=128)
        r.set_defaults(do=do)
    a = p.parse_args()
    a.do(a)


if __name__ == "__main__":
    main()
