"""Reader of one bus-share sitting (packet K-11, first step). Prints figures, decides nothing.
Provenance: written in this repository for batch V3, 2026-12-15. Consumer: scripts/bench/bus_share.sh.
A window is steps 16 to the last of a run. The counters are cumulative; their value at a window's
edge is interpolated between the two samples around it, and a window the samples do not cover stops
the reader. Bytes a step expects come from evidence/m1/bytes (K-10): what the model must read once.
Usage: python3 bus_share.py <sitting dir> [arm the tokens are compared with, without its -8bit]"""
import bisect
import statistics
import sys

NOMINAL = 68.25  # GB/s: the M1's 128-bit LPDDR4X-4266 bus, 16 B x 4.2656 GT/s
SKIP = 16
# K-10's bytes of one decode step: codes, other language floats, recurrent state, and 12,288 B of K/V
# a cached token at the middle of the window (1,024 prompt tokens, steps 16 to 255).
REST = 47990976 + 20201472 + 12288 * (1024 + (16 + 256) // 2)
STEP = {"8bit": 751894528 + REST, "4bit": 375947264 + REST}


def main(d, base="ours-gather"):
    times, rows = [], []
    for line in open(d + "/bus.log"):
        f = line.split()
        if len(f) != 11:
            continue  # the last line, cut when the meter was stopped
        times.append(int(f[1]))
        rows.append({k: int(v) for k, v in (x.split("=") for x in f[2:])})
    gaps = [b - a for a, b in zip(times, times[1:])]
    print("samples %d, median gap %.1f ms, longest %.1f ms" % (len(times), statistics.median(gaps) / 1e6, max(gaps) / 1e6))

    def at(t, k):
        i = bisect.bisect_right(times, t)
        if not 0 < i < len(times):
            raise SystemExit("refused: the meter does not cover a window")
        a, b = times[i - 1], times[i]
        return rows[i - 1][k] + (rows[i][k] - rows[i - 1][k]) * (t - a) / (b - a)

    def rates(t0, t1):
        return {k: (at(t1, k) - at(t0, k)) / (t1 - t0) for k in rows[0]}  # bytes per ns = GB/s

    arms, arm, tokens = {}, None, {}
    ceiling = {}
    for line in open(d + "/runs.log"):
        f = line.split()
        if f[0] == "arm":
            arm, steps = f[1], []
        elif f[0] == "known":
            t0, t1, rd, wr = map(int, f[2:])
            r = rates(t0, t1)
            ceiling[f[1]] = r
            print("known %-8s counted GPU read %.4f and write %.4f of the bytes asked; all agents %.2f GB/s read, %.2f write" % (
                f[1], r["GFX_DCS_RD"] * (t1 - t0) / rd, r["GFX_DCS_WR"] * (t1 - t0) / wr if wr else float("nan"),
                r["DCS_RD"], r["DCS_WR"]))
        elif f[0] == "idle":
            arms.setdefault("idle", []).append((rates(int(f[1]), int(f[2])), None))
        elif f[0] == "step":
            steps.append((int(f[2]), int(f[3])))
            tokens.setdefault(arm, []).append(f[4])
        elif f[0] == "done":
            w = steps[SKIP:]
            arms.setdefault(arm, []).append((rates(w[0][0], w[-1][1]), (w[-1][1] - w[0][0]) / len(w)))
    top = max(r["DCS_RD"] + r["DCS_WR"] for r in ceiling.values())
    print("ceiling: nominal %.2f GB/s; most this sitting moved under known traffic %.2f GB/s\n" % (NOMINAL, top))
    print("median of the runs (lowest to highest of the total in brackets); GB/s over the decode window")
    print("%-20s %8s %8s %8s %7s %7s %18s %9s %9s %10s %9s" % ("arm", "ms/step", "GPU rd", "GPU wr", "CPU", "screen",
          "all agents", "% nominal", "% reached", "GPU MB/stp", "x K-10"))
    for name, runs in arms.items():
        m = {k: statistics.median(r[k] for r, _ in runs) for k in rows[0]}
        totals = sorted(r["DCS_RD"] + r["DCS_WR"] for r, _ in runs)
        total = statistics.median(totals)
        cpu = sum(m[k] for k in m if "CPU" in k)
        line = "%-20s %8s %8.2f %8.2f %7.2f %7.2f %7.2f (%.2f-%.2f) %8.1f%% %8.1f%%" % (
            name, "-" if runs[0][1] is None else "%.2f" % (statistics.median(s for _, s in runs) / 1e6), m["GFX_DCS_RD"],
            m["GFX_DCS_WR"], cpu, m["DISP_DCS_RD"], total, totals[0], totals[-1], 100 * total / NOMINAL, 100 * total / top)
        if runs[0][1] is not None:
            per = statistics.median(r["GFX_DCS_RD"] * s for r, s in runs)
            line += " %10.1f %9.3f" % (per / 1e6, per / STEP[name.rsplit("-", 1)[1]])
        print(line)
    for q in ("8bit", "4bit"):
        seqs = {a: t for a, t in tokens.items() if a.endswith(q)}
        ref = seqs[base + "-" + q]
        for a, t in seqs.items():
            same = next((i for i, (x, y) in enumerate(zip(ref, t)) if x != y), len(t))
            print("tokens of %-18s equal %s for the first %d of %d" % (a, base, same, len(t)))


main(*sys.argv[1:])
