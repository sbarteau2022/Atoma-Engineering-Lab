"""Provenance: written here for the HyperCore overlap diagnostic, outside scoring.
Run from the repository root with the release writer_stream test binary, a
local MLX checkpoint directory and a fresh output directory, in that order.
"""
import argparse
import csv
import os
from pathlib import Path
from statistics import median
import subprocess
import tempfile


def parse(text, prompt, new, mode):
    counters, steps, done, verified = [], [], [], []
    tables = {"BOUNDARY": counters, "STEP": steps, "DONE": done, "VERIFIED": verified}
    for line in text.splitlines():
        parts = line.split()
        if parts and parts[0] in tables:
            tables[parts[0]].append(dict(x.split("=", 1) for x in parts[1:]))
    if len(done) != 1 or len(verified) != 1 or verified[0]["manifest"] != done[0]["manifest"]:
        raise ValueError("expected one replay-verified run")
    end = done[0]
    if [int(end[k]) for k in ("width", "waves", "completions", "tokens")] != [8, 4, 32, 32 * new]:
        raise ValueError("wrong closed workload")
    if len(counters) != len(steps) or len(steps) != 4 * (new + (prompt - 1) // 64):
        raise ValueError("missing boundary events")
    times = [[] for _ in range(4)]
    previous = (0, 0, 0)
    at = 0
    for i, (c, s) in enumerate(zip(counters, steps)):
        wave, step = divmod(i, len(steps) // 4)
        if (int(c["wave"]), int(c["step"]), int(s["wave"])) != (wave, step, wave):
            raise ValueError("unexpected step order")
        current = tuple(int(c[k]) for k in ("enqueued", "used", "dropped"))
        held = current[0] - current[1] - current[2]
        if (c["on"] != str(mode != "off").lower() or held < 0 or held > 8
                or c["held"] != str(held != 0).lower() or (mode == "off" and any(current))
                or any(x < y for x, y in zip(current, previous))):
            raise ValueError("inconsistent overlap accounting")
        previous = current
        if int(s["at_ns"]) <= at or int(s["tokens"]) != (0 if step < (prompt - 1) // 64 else 8):
            raise ValueError("unexpected timing or width")
        at = int(s["at_ns"])
        if int(s["tokens"]):
            times[wave].append(at)
    if mode == "guard" and (previous[2] or held):
        raise ValueError("guard left speculative work behind")
    if mode != "off" and not previous[1]:
        raise ValueError("no overlap reuse observed")
    gaps = [[(y - x) / 1e6 for x, y in zip(t, t[1:])] for t in times]
    identity = (end["tokens_sha256"], end["receipts_sha256"], end["receipts"])
    return identity, [median(v[0] for v in gaps), median(x for v in gaps for x in v[1:-1]),
                      median(v[-1] for v in gaps), *previous]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "model", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    rows = []
    for prompt, new in ((64, 64), (62, 64), (66, 64), (64, 62), (64, 66)):
        identities = set()
        for i, mode in enumerate(("on", "guard", "off", "off", "guard", "on")):
            path = args.out / f"p{prompt}-n{new}-{i}-{mode}.txt"
            with tempfile.TemporaryDirectory() as tmp, path.open("w") as log:
                env = dict(os.environ, OM_WRITER_MODEL=str(args.model.resolve()), OM_WRITER_RUN=tmp,
                           OM_WRITER_WIDTH="8", OM_WRITER_COMPLETIONS="32", OM_WRITER_VERIFY="1",
                           OM_WRITER_PROMPT=str(prompt), OM_WRITER_NEW=str(new), OM_WRITER_BOUNDARY=mode)
                subprocess.run([str(args.binary.resolve()), "--ignored", "--nocapture", "--test-threads=1"],
                               cwd="crates/om-drive", stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
            text = path.read_text()
            identity, values = parse(text, prompt, new, mode)
            wall = int(next(x.split("wall_ns=")[1].split()[0] for x in text.splitlines() if x.startswith("DONE ")))
            ttft = [int(x.split(" ns=")[1]) for x in text.splitlines() if x.startswith("TTFT ")]
            if len(ttft) != 32 or wall <= 0:
                raise ValueError("expected all first tokens and a positive clock")
            values.extend([median(ttft) / 1e6, 32 * new * 1e9 / wall])
            identities.add(identity)
            if len(identities) != 1:
                raise ValueError(f"token or receipt mismatch at {path}")
            rows.append([prompt, new, i, mode, *values])
            print("verified", *rows[-1], flush=True)
    with (args.out / "diagnostic.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow("prompt new position overlap first_ms middle_ms last_ms enqueued used dropped ttft_ms tokens_s".split())
        writer.writerows(rows)


if __name__ == "__main__":
    main()
