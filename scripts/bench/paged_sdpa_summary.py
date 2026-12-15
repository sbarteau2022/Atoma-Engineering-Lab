#!/usr/bin/env python3
# Provenance: written in this repository for PR-PAGED-1 (ONE_MIND.md section 6); first
# commit bf652ed. No source repository.
"""Reads the raw samples of a PR-PAGED-1 sitting and applies the frozen rules.

The rules are those of ONE_MIND.md section 6, PR-PAGED-1. This script is the
only reading of a sitting: the harness's own printed medians are not a result.

Usage: paged_sdpa_summary.py RAW_SAMPLES.csv > summary.txt
Exit status: 0 when every cell was read, 1 on any malformed or missing input.

Input columns (one row per arm per round):
  cell,phase,ctx,M,arm,round,us,parity_ok,kind,blocks
Pairs compared round by round within a cell:
  decode: A1_paged against B_mlx_sdpa
  verify: V_rows_rr{R} against S_seq_m1_rr{R}, for R in 1, 2, 4
"""

import csv
import random
import statistics
import sys

SEED = 20261213
RESAMPLES = 10000
ROUNDS = 30
DECODE_CTX = (1024, 4096, 8192, 16384, 32768)
VERIFY_CTX = (4096, 8192, 16384, 32768)
VERIFY_M = (2, 4, 8, 16)
RR = (1, 2, 4)


class Bad(Exception):
    pass


def load(path):
    need = ["cell", "phase", "ctx", "M", "arm", "round", "us", "parity_ok", "kind", "blocks"]
    cells = {}
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        if r.fieldnames != need:
            raise Bad(f"summary: header is not {','.join(need)} (got={r.fieldnames})")
        for n, row in enumerate(r, start=2):
            if row["parity_ok"] != "1":
                raise Bad(f"summary: a timed sample without parity (line={n}, cell={row['cell']})")
            key = (row["phase"], int(row["ctx"]), int(row["M"]))
            arm = cells.setdefault(key, {}).setdefault(row["arm"], {})
            rnd = int(row["round"])
            if rnd in arm:
                raise Bad(f"summary: round given twice (line={n}, arm={row['arm']}, round={rnd})")
            us = float(row["us"])
            if not us > 0.0:
                raise Bad(f"summary: a time that is not positive (line={n}, us={row['us']})")
            arm[rnd] = (us, row["kind"], row["blocks"])
    return cells


def paired(cells, key, cand, base):
    if key not in cells:
        raise Bad(f"summary: cell missing (phase={key[0]}, ctx={key[1]}, M={key[2]})")
    arms = cells[key]
    for a in (cand, base):
        if a not in arms:
            raise Bad(f"summary: arm missing (cell={key}, arm={a})")
    rounds = sorted(arms[cand])
    if rounds != sorted(arms[base]) or rounds != list(range(len(rounds))):
        raise Bad(f"summary: arms do not hold the same rounds 0..n-1 (cell={key}, arms={cand},{base})")
    if len(rounds) != ROUNDS:
        raise Bad(f"summary: not exactly {ROUNDS} rounds (cell={key}, rounds={len(rounds)})")
    c = [arms[cand][i][0] for i in rounds]
    b = [arms[base][i][0] for i in rounds]
    kinds = {arms[cand][i][1:] for i in rounds}
    if len(kinds) != 1:
        raise Bad(f"summary: kernel kind or blocks changed between rounds (cell={key}, arm={cand})")
    return c, b, kinds.pop()


def ratio_ci(num, den, rng, level):
    """Median(num)/median(den), with a paired percentile bootstrap interval."""
    n = len(num)
    point = statistics.median(num) / statistics.median(den)
    rs = []
    for _ in range(RESAMPLES):
        idx = [rng.randrange(n) for _ in range(n)]
        rs.append(statistics.median([num[i] for i in idx]) / statistics.median([den[i] for i in idx]))
    rs.sort()
    tail = (1.0 - level) / 2.0
    return point, rs[int(tail * RESAMPLES)], rs[int((1.0 - tail) * RESAMPLES) - 1]


def q(v, p):
    s = sorted(v)
    x = p * (len(s) - 1)
    lo = int(x)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (x - lo) * (s[hi] - s[lo])


def describe(v):
    return f"median={statistics.median(v):.1f} iqr={q(v, .75) - q(v, .25):.1f} p5={q(v, .05):.1f} p95={q(v, .95):.1f}"


def main(argv):
    if len(argv) != 2:
        print("usage: paged_sdpa_summary.py RAW_SAMPLES.csv", file=sys.stderr)
        return 1
    try:
        cells = load(argv[1])
        rng = random.Random(SEED)
        print(f"PR-PAGED-1 summary of {argv[1]} (bootstrap: {RESAMPLES} paired resamples, seed {SEED})")
        print("decode: ratio = median(A1_paged) / median(B_mlx_sdpa), lower is better")
        decode = {}
        for ctx in DECODE_CTX:
            a, b, (kind, blocks) = paired(cells, ("decode", ctx, 1), "A1_paged", "B_mlx_sdpa")
            pt, lo, hi = ratio_ci(a, b, rng, 0.95)
            decode[ctx] = (lo, hi)
            print(f"  ctx={ctx} kind={kind} blocks={blocks} A1 {describe(a)} | B {describe(b)} | "
                  f"ratio={pt:.3f} ci95=[{lo:.3f}, {hi:.3f}]")
        dec_pass = all(decode[c][1] <= 1.10 for c in (8192, 32768))
        dec_kill = decode[32768][0] > 1.25
        verdict = "PASS" if dec_pass else ("KILL" if dec_kill else "INCONCLUSIVE")
        print(f"decode verdict: {verdict}")
        print("verify: speedup = median(S_seq_m1_rrR) / median(V_rows_rrR), higher is better")
        for ctx in VERIFY_CTX:
            for m in VERIFY_M:
                best = None
                for rr in RR:
                    v, s, (kind, blocks) = paired(cells, ("verify", ctx, m), f"V_rows_rr{rr}", f"S_seq_m1_rr{rr}")
                    pt, lo, hi = ratio_ci(s, v, rng, 0.99)
                    print(f"  ctx={ctx} M={m} rr={rr} blocks={blocks} V {describe(v)} | S {describe(s)} | "
                          f"speedup={pt:.3f} ci99=[{lo:.3f}, {hi:.3f}]")
                    if best is None or lo > best[1]:
                        best = (rr, lo, hi)
                win = best[1] > 1.0
                print(f"  ctx={ctx} M={m} band: {'WIN' if win else 'NO WIN'} (rr={best[0]}, ci99 lower={best[1]:.3f})")
                if ctx == 32768 and m == 8 and not win:
                    print("  kill rule met at ctx=32768 M=8: row sharing does not win on this machine")
        return 0
    except (Bad, ValueError, OSError) as e:
        print(str(e), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
