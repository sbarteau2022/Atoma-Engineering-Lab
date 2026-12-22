# Provenance: written in this repository for packet GDN-REPLAY (PR-GDN-REPLAY-1), 2026-12-21, on the pattern of
# scripts/bench/spec_s1_read.py. Consumers: scripts/bench/gdn_replay.sh, scripts/bench/tests/test_gdn_replay_read.sh.
"""The reader of PR-GDN-REPLAY-1 (ONE_MIND.md §6). Every figure is derived here from the records
`parity verify-time ... --gdn-verify both` wrote; nothing the runner prints is a verdict.

    python3 -I scripts/bench/gdn_replay_read.py <record> [<record> ...]     one record per checkpoint

A `dry` record carries no times or peaks: its cells, modes and commit digests are checked and nothing else is
printed. Exit 0: every record is whole (and, for a run, the table and the lines are printed). Exit 1: a record is
malformed, a cell or mode is missing, repeated or unexpected, or the two modes of a cell committed different bytes.
"""
import statistics
import sys

CONTEXTS = (128, 512, 1024)
WIDTHS = (2, 4, 8, 16)
MODES = ("keep", "replay")
VOID_SPREAD = 1.25
STATE_BYTES = 18 * 1048576  # one gated-delta state of Qwen3.5-0.8B (18 layers), ONE_MIND 3.4.5.6
R_LOW, R_HIGH = 0.98, 1.05  # H-GR-1
ROUNDS = 20  # timed rounds of a run record, fixed by the block
MIN_TIMED = 22  # non-VOID cells a checkpoint needs for the time lines (2/3 of 33), else INCONCLUSIVE


def arms(m):
    mid = (m - 1) // 2
    return ["full", "0"] + ([str(mid)] if mid > 0 else [])


def fail(msg):
    print(f"gdn_replay_read: {msg}", file=sys.stderr)
    sys.exit(1)


def quartiles(xs):
    q = statistics.quantiles(xs, n=4, method="inclusive")
    return q[0], statistics.median(xs), q[2]


def read(path):
    try:
        lines = open(path, encoding="ascii").read().split("\n")
    except (OSError, UnicodeDecodeError) as e:
        fail(f"{path}: {e}")
    if lines[-1] != "" or len(lines) < 3:
        fail(f"{path}: not a whole record (no final newline)")
    lines.pop()
    if lines[0] not in ("PR-GDN-REPLAY-1 run", "PR-GDN-REPLAY-1 dry"):
        fail(f"{path}: first line is not a PR-GDN-REPLAY-1 record")
    dry = lines[0].endswith("dry")
    head, passes, end = {}, {}, None
    for n, line in enumerate(lines[1:], 2):
        w = line.split(" ")
        where = f"{path}:{n}"
        if end is not None:
            fail(f"{where}: text after the end line")

        def number(x, what):
            if dry:
                if x != "-":
                    fail(f"{where}: a dry record holds a {what}")
                return None
            if not x.isdigit() or int(x) == 0:
                fail(f"{where}: not a {what} ({x})")
            return int(x)

        if w[0] == "pass":
            if len(w) != 13 or w[7] != "next" or w[9] != "peak" or w[11] != "snap":
                fail(f"{where}: a pass line is not `pass P round M arm mode ns next ns peak bytes snap hex64`")
            try:
                p, rnd, m = int(w[1]), int(w[2]), int(w[3])
            except ValueError:
                fail(f"{where}: P, round or M is not a number")
            arm, mode = w[4], w[5]
            if p not in CONTEXTS or m not in WIDTHS or arm not in arms(m) or mode not in MODES:
                fail(f"{where}: an unexpected cell ({p} {m} {arm} {mode})")
            snap = w[12]
            if len(snap) != 64 or any(c not in "0123456789abcdef" for c in snap):
                fail(f"{where}: the snapshot digest is not a whole SHA-256 (64 lowercase hex)")
            key = (p, m, arm, mode, rnd)
            if key in passes:
                fail(f"{where}: a repeated pass {key}")
            passes[key] = (number(w[6], "time"), number(w[8], "time"), number(w[10], "peak"), snap)
        elif w[0] == "solo":
            continue  # PR-SPEC-S1's single steps ride along; this block reads none of them
        elif w[0] == "end":
            if len(w) != 2 or not w[1].isdigit():
                fail(f"{where}: a malformed end line")
            end = int(w[1])
        elif w[0] == "kernel_answer" and len(w) == 3 and f"kernel_answer {w[1]}" not in head:
            # verify_time.rs writes one per engine (`verify` in the head, `off` after the passes)
            head[f"kernel_answer {w[1]}"] = w[2]
        elif len(w) >= 2 and w[0] not in head:
            head[w[0]] = " ".join(w[1:])
        else:
            fail(f"{where}: an unknown or repeated line ({w[0]})")
    if end is None:
        fail(f"{path}: no end line")
    if end != len(passes):
        fail(f"{path}: the end line counts {end} passes, the record holds {len(passes)}")
    for k in ("kernel_answer verify", "kernel_answer off"):
        if k not in head:
            fail(f"{path}: no `{k}` line")
    if head["kernel_answer verify"] != head["kernel_answer off"]:
        fail(f"{path}: the two engines answered with different kernels")
    if head.get("gdn_verify") != "both":
        fail(f"{path}: the head does not say `gdn_verify both`")
    try:
        rounds = int(head["rounds"])
    except (KeyError, ValueError):
        fail(f"{path}: no rounds line")
    if dry and rounds != 0 or not dry and rounds != ROUNDS:
        fail(f"{path}: rounds {rounds} does not fit a {'dry' if dry else 'run'} record")
    cells = [(p, m, a) for p in CONTEXTS for m in WIDTHS for a in arms(m)]
    for p, m, a in cells:
        for rnd in range(rounds + 1):
            got = [passes.get((p, m, a, mode, rnd)) for mode in MODES]
            if None in got:
                fail(f"{path}: cell P={p} M={m} arm={a} round={rnd} lacks a mode")
            if got[0][3] != got[1][3]:
                fail(f"{path}: H-GR-0 fails: P={p} M={m} arm={a} round={rnd} keep={got[0][3]} replay={got[1][3]}")
    expect = len(cells) * len(MODES) * (rounds + 1)
    if len(passes) != expect:
        fail(f"{path}: {len(passes)} passes, {expect} expected")
    return head, dry, rounds, passes, cells


def main(paths):
    if not paths:
        fail("usage: gdn_replay_read.py <record> [<record> ...]")
    labels = set()
    out, h1_bad, h1_low, h2_bad, voids, thin = [], [], [], [], 0, []
    any_run = False
    for path in paths:
        head, dry, rounds, passes, cells = read(path)
        label = head.get("checkpoint_label", "?")
        if label in labels:
            fail(f"{path}: checkpoint {label} read twice")
        labels.add(label)
        if dry:
            print(f"{label}: dry record whole: {len(cells)} cells x 2 modes, every commit equal (H-GR-0 on the dry round)")
            continue
        any_run = True
        timed = 0
        out.append(f"{label}: P M arm | keep ms (q1-q3) | replay ms (q1-q3) | r | keep peak MB | replay peak MB | saving MB")
        for p, m, a in cells:
            t = {mode: [passes[(p, m, a, mode, r)][0] for r in range(1, rounds + 1)] for mode in MODES}
            pk = {mode: [passes[(p, m, a, mode, r)][2] for r in range(1, rounds + 1)] for mode in MODES}
            qt = {mode: quartiles(t[mode]) for mode in MODES}
            void = any(qt[mode][2] > VOID_SPREAD * qt[mode][0] for mode in MODES)
            r = qt["replay"][1] / qt["keep"][1]
            peak = {mode: statistics.median(pk[mode]) for mode in MODES}
            s = peak["keep"] - peak["replay"]
            need = 0.5 * (m - 1) * STATE_BYTES if m >= 4 else 1
            if s < need:
                h2_bad.append(f"{label} P={p} M={m} {a} saving {s / 1e6:.1f} MB < {need / 1e6:.1f}")
            if void:
                voids += 1
            else:
                timed += 1
                if r < R_LOW:
                    h1_low.append(f"{label} P={p} M={m} {a} r={r:.3f}")
                if m <= 8 and r > R_HIGH:
                    h1_bad.append(f"{label} P={p} M={m} {a} r={r:.3f}")
            ms = lambda q: f"{q[1] / 1e6:.2f} ({q[0] / 1e6:.2f}-{q[2] / 1e6:.2f})"
            out.append(
                f"{label}: {p} {m} {a} | {ms(qt['keep'])} | {ms(qt['replay'])} | {r:.3f}{' VOID' if void else ''} | "
                f"{peak['keep'] / 1e6:.1f} | {peak['replay'] / 1e6:.1f} | {s / 1e6:.1f}"
            )
        if timed < MIN_TIMED:
            thin.append(f"{label} {timed}/{len(cells)} timed")
    if not any_run:
        return
    print("\n".join(out))
    print("H-GR-0 HOLDS: every pass of every cell and round committed the same bytes in both modes")
    print(f"VOID cells (time lines): {voids}")
    if thin:
        print(f"H-GR-1 INCONCLUSIVE: fewer than {MIN_TIMED} non-VOID cells: " + "; ".join(thin))
    else:
        if h1_low:
            print("H-GR-1 LOWER BOUND MISSED (replay faster; the byte model is wrong there): " + "; ".join(h1_low))
        print("H-GR-1 upper bound (M <= 8) " + ("HOLDS" if not h1_bad else "MISSED: " + "; ".join(h1_bad)))
    print("H-GR-2 " + ("HOLDS" if not h2_bad else "MISSED: " + "; ".join(h2_bad)))
    if thin:
        print("DECISION: INCONCLUSIVE; keep stays the default and the sitting is repeated under the block's conditions")
    elif h1_low:
        print("DECISION: keep stays the default; replay is not made the default until the byte model of 3.4.5.6 is "
              "corrected for the cells named; GR-2 is written up")
    elif h2_bad:
        print("DECISION: keep stays the default and replay stays a test setting; the saving model is wrong for the "
              "cells named and is corrected before GR-2 is written up")
    elif h1_bad:
        print("DECISION: keep stays the default; replay is the setting for memory-bound runs; GR-2 is written up")
    else:
        print("DECISION: replay becomes the MLX default for verify passes; GR-2 is written up under its own block")

if __name__ == "__main__":
    main(sys.argv[1:])
