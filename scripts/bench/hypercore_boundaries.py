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


def delivered(text):
    """Check all request identities and bound clocks by their wave's first delivery."""
    first = {}
    last = wall = 0
    ttft = {}
    for line in text.splitlines():
        if not line.startswith(("STEP ", "TTFT ", "DONE ")):
            continue
        event, *parts = line.split()
        fields = dict(item.split("=", 1) for item in parts)
        if event == "DONE":
            wall = int(fields["wall_ns"])
        elif event == "STEP":
            last = int(fields["at_ns"])
            if int(fields["tokens"]):
                first.setdefault(int(fields["wave"]), last)
        else:
            wave, request = int(fields["wave"]), int(fields["id"])
            if request in ttft or not 1 <= request <= 32 or wave != (request - 1) // 8:
                raise ValueError("duplicate request or wrong wave")
            ttft[request] = int(fields["ns"])
    # parse() already checked the step clock and the single DONE marker.
    if not 0 < last <= wall or len(ttft) != 32 or any(not 0 < t <= first.get((r - 1) // 8, 0) for r, t in ttft.items()):
        raise ValueError("incomplete deliveries or inconsistent clocks")
    return wall, median(ttft.values())


def observer_tail(text, arm):
    marker = [line for line in text.splitlines() if line.startswith("OBSERVER ")]
    if len(marker) != 1 or not marker[0].startswith(f"OBSERVER arm={arm} routes="):
        raise ValueError("missing observer measurement")
    routes = int(marker[0].split("routes=")[1])
    if not (routes == 0 if arm == "disabled" else 0 < routes <= 264):
        raise ValueError("wrong observer arm")
    gaps = []
    last = {}
    for line in text.splitlines():
        if line.startswith("STEP "):
            step = dict(x.split("=", 1) for x in line.split()[1:])
            wave, at = step["wave"], int(step["at_ns"])
            if wave in last:
                gaps.append(at - last[wave])
            last[wave] = at
    if len(last) != 4 or len(gaps) != 252 or min(gaps) <= 0:
        raise ValueError("incomplete observer trace")
    # Keep the slow boundary gaps in the headline p99. Report the interior
    # separately to locate drains and record the wave position of the tail.
    index = sorted(range(len(gaps)), key=gaps.__getitem__)[(len(gaps) - 1) * 99 // 100]
    interior = sorted(g for i, g in enumerate(gaps) if i % 63 not in (0, 62))
    return [gaps[index] / 1e6, index % 63 + 1, interior[(len(interior)-1)*99//100] / 1e6]


def prefill_cost(text, arm):
    def fields(tag):
        return [dict(x.split("=", 1) for x in line.split()[1:])
                for line in text.splitlines() if line.startswith(tag + " ")]

    marker, = fields("PREFILL")
    count = int(marker["pipelined"])
    if marker["arm"] != arm or count != {"serial": 0, "pipeline": 28}[arm]:
        raise ValueError("unexpected prefill pipeline count")
    costs = fields("COST")
    if [int(c["step"]) for c in costs] != list(range(256)):
        raise ValueError("missing stage costs")
    if int(marker["peak"]) < 0 or any(int(c[k]) < 0 for c in costs for k in ("wait", "record", "journal")):
        raise ValueError("invalid stage measurement")
    # The observed gap includes the current checkpoint and the current record.
    def cost(step, key):
        return median(int(c[key]) for c in costs[step::64]) / 1e6

    return [count, int(marker["peak"]) or "", *(cost(i, k) for i in range(4)
                                               for k in ("wait", "record", "journal"))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "model", "out"):
        parser.add_argument(name, type=Path)
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument("--prefill", action="store_true", help="fresh prompt pipeline vs serial")
    experiment.add_argument("--observer", action="store_true", help="ABBA and BAAB observer overhead with fixed overlap")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    rows = []
    fixed = args.observer or args.prefill
    cases = [(64, 64)] if fixed else [(64, 64), (62, 64), (66, 64), (64, 62), (64, 66)]
    arms = ("disabled", "mirror", "mirror", "disabled") if args.observer else ("on", "guard", "off", "off", "guard", "on")
    if args.observer:
        arms += ("mirror", "disabled", "disabled", "mirror")
    if args.prefill:
        arms = tuple("serial" if c == "A" else "pipeline" for c in "ABBABAAB")
    for prompt, new in cases:
        identities = set()
        for i, arm in enumerate(arms):
            mode = "on" if fixed else arm
            path = args.out / f"p{prompt}-n{new}-{i}-{arm}.txt"
            with tempfile.TemporaryDirectory() as tmp, path.open("w") as log:
                env = dict(os.environ, OM_WRITER_MODEL=str(args.model.resolve()), OM_WRITER_RUN=tmp,
                           OM_WRITER_WIDTH="8", OM_WRITER_COMPLETIONS="32", OM_WRITER_VERIFY="1",
                           OM_WRITER_PROMPT=str(prompt), OM_WRITER_NEW=str(new), OM_WRITER_BOUNDARY=mode,
                           OM_WRITER_OBSERVER=arm if args.observer else "mirror" if args.prefill else "",
                           OM_WRITER_PREFILL=arm if args.prefill else "")
                subprocess.run([str(args.binary.resolve()), "--ignored", "--nocapture", "--test-threads=1"],
                               cwd="crates/om-drive", stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
            text = path.read_text()
            identity, values = parse(text, prompt, new, mode)
            wall, ttft = delivered(text)
            values.extend([ttft / 1e6, 32 * new * 1e9 / wall])
            identities.add(identity)
            if len(identities) != 1:
                raise ValueError(f"token or receipt mismatch at {path}")
            if fixed:
                values.extend(observer_tail(text, arm if args.observer else "mirror"))
            if args.prefill:
                values.extend(prefill_cost(text, arm))
            rows.append([prompt, new, i, arm, *values])
            print("verified", *rows[-1], flush=True)
    with (args.out / "diagnostic.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        header = "prompt new position overlap first_ms middle_ms last_ms enqueued used dropped ttft_ms tokens_s".split()
        if fixed:
            header[3] = "observer" if args.observer else "prefill"
            header.extend(["p99_gap_ms", "p99_step", "interior_p99_ms"])
        if args.prefill:
            header.extend(["pipelined", "peak_bytes"])
            header.extend(f"{k}{i}_ms" for i in range(4) for k in ("wait", "record", "journal"))
        writer.writerow(header)
        writer.writerows(rows)


if __name__ == "__main__":
    main()
