"""Provenance: written here. Rescore M1 overlap and Linux CPU copy experiments."""
import csv
import hashlib
import math
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parents[2] / "evidence/hypercore/twins"
DIGESTS = {4: "3b933bb30308a7bb118485b6c460c3184bd7af81d8a17828c502237e3f949220",
           8: "97fd63ef73b265a18fa0b931dad2fa97a9f9789ba6a86c2d8e2a0b29fb107ded"}
SHAPES = [(64, 64), (62, 64), (66, 64), (64, 62), (64, 66)]
MODES = ("on", "guard", "off", "off", "guard", "on")
MEASURES = ("first_ms", "middle_ms", "last_ms", "ttft_ms", "tokens_s")


def boundaries(rows):
    if len(rows) != 6 * len(SHAPES):
        raise ValueError("incomplete diagnostic")
    for i, (prompt, new) in enumerate(SHAPES):
        cells = rows[6*i:6*i+6]
        for j, (r, mode) in enumerate(zip(cells, MODES)):
            if (int(r["prompt"]), int(r["new"]), int(r["position"]), r["overlap"]) != (prompt, new, j, mode):
                raise ValueError("wrong shape or ordering")
            used = 0 if mode == "off" else (new - 2) * 32
            lost = 32 if mode == "on" else 0
            if [int(r[k]) for k in ("enqueued", "used", "dropped")] != [used + lost, used, lost]:
                raise ValueError("unexpected speculative work")
            if not all(math.isfinite(float(r[k])) and float(r[k]) > 0 for k in MEASURES):
                raise ValueError("bad clock")
        # Mirror positions around the two off runs to balance linear drift.
        def ratio(k):
            return (float(cells[1][k]) + float(cells[4][k])) / (float(cells[0][k]) + float(cells[5][k]))
        yield [prompt, new, *(100 * (ratio(k) - 1) for k in MEASURES)]


def copies(rows):
    if len(rows) != 288:
        raise ValueError("expected 6 cells of 12 four-position blocks")
    records = iter(rows)
    for stride in (0, 1):
        for layers, dim in ((2, 128), (6, 256), (8, 256)):
            times = {"parallel": [], "serial": []}
            wins = 0
            for block in range(12):
                for pos in range(4):
                    r = next(records)
                    mode = "parallel" if (pos in (0, 3)) != bool(block % 2) else "serial"
                    if ([int(r[k]) for k in ("layers", "heads", "dim", "strided", "block", "pos", "calls")]
                            != [layers, 2, dim, stride, block, pos, 32] or r["mode"] != mode or int(r["ns"]) <= 0):
                        raise ValueError("invalid copy block")
                    times[mode].append(int(r["ns"]) / 32)
                wins += sum(times["serial"][-2:]) < sum(times["parallel"][-2:])
            yield [layers, stride, median(times["parallel"]), median(times["serial"]), wins]


if __name__ == "__main__":
    for bits, digest in DIGESTS.items():
        source = (DATA / f"boundary-{bits}.csv").read_text()
        if hashlib.sha256(source.replace("\n", "\r\n").encode()).hexdigest() != digest:
            raise ValueError("hosted diagnostic digest differs")
        values = list(boundaries(list(csv.DictReader(source.splitlines()))))
        print(bits, "bit guard vs ordinary overlap, percent change", *MEASURES)
        for p, n, *v in values:
            print(p, n, *(round(x, 2) for x in v))
        print("median", *(round(median(v), 2) for v in list(zip(*values))[2:]))
    print("layers strided parallel_ns serial_ns serial_block_wins")
    with (DATA / "writeback.csv").open() as f:
        for row in copies(list(csv.DictReader(f))):
            print(*row)
