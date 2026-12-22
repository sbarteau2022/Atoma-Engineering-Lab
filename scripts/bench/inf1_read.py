# Provenance: written in this repository for packets S-6 and S-8 (PR-INF-1-M1, PR-INF-1-M1b), 2026-12-16. Consumers: the
# ledger rows of both sittings in ONE_MIND.md; scripts/repro/all.sh.
"""Reads a sitting of PR-INF-1-M1 or PR-INF-1-M1b and prints the conditions, the cells and G-STAT's verdicts.

    python3 -I scripts/bench/inf1_read.py <out dir>          PR-INF-1-M1, the sitting of R-035
    python3 -I scripts/bench/inf1_read.py <out dir> m1b      PR-INF-1-M1b
    python3 -I scripts/bench/inf1_read.py <out dir> m1c      PR-INF-1-M1c
    python3 -I scripts/bench/inf1_read.py <out dir> m1d      PR-INF-1-M1d

Exit 0 when the files could be read, whatever they say; a broken or missing line is exit 1 and names itself. Files of
a dry run hold no times: the conditions are read and no figure is made.
"""
import json
import os
import random
import re
import statistics
import sys

# Of each block: its arms, the pairs it judges (the first arm of a pair is the one that wins or loses), its seed, and
# the arms whose text must equal another's byte for byte.
BLOCKS = {
    "m1": (("ours", "mlxlm", "omlx"), (("ours", "mlxlm"), ("ours", "omlx")), 20261215, ()),
    "m1b": (("before", "after", "nooverlap", "mlxlm", "omlx"),
            (("after", "before"), ("after", "nooverlap"), ("nooverlap", "before"), ("after", "mlxlm"), ("after", "omlx")),
            20261216,
            (("after", "before"), ("nooverlap", "before"))),
    "m1c": (("now", "mlxlm", "omlx"), (("now", "mlxlm"), ("now", "omlx")), 20261222, ()),
    "m1d": (("now", "mlxlm"), (("now", "mlxlm"),), 20261222, ()),
}
CELLS = [(q, size, n) for q in ("8bit", "4bit") for size in (4000, 16000) for n in (1, 2, 4)]
METRICS = ("ttft ms", "decode tok/s", "aggregate tok/s")
NEW, ROUNDS, RESAMPLES = 256, 5, 10000
BAND = (0.965, 1.035)  # PR-INF-1-M1b and -M1c: a median ratio in here is reported and decides no packet
BANDED = ("m1b", "m1c", "m1d")


def stop(why):
    print("inf1_read: " + why, file=sys.stderr)
    raise SystemExit(1)


def load(out, arms):
    """{(arm, round, cell): [request, ...]} in stream order."""
    rows = {}
    with open(out + "/raw.jsonl") as f:
        for number, line in enumerate(f, 1):
            try:
                d = json.loads(line)
                tag, size, n = d["label"].split()
                r, q, arm = tag.split("-")
                key = (arm, int(r[1:]), (q, int(size), int(n)))
            except (ValueError, KeyError) as e:
                stop("raw.jsonl line %d cannot be read (%r)" % (number, e))
            if arm != d["arm"] or arm not in arms or key[2] not in CELLS:
                stop("raw.jsonl line %d names no arm and cell of the block (%s)" % (number, d["label"]))
            rows.setdefault(key, []).append(d)
    for key, asked in rows.items():
        if [d["stream"] for d in asked] != list(range(key[2][2])):
            stop("%s: streams %s, wanted each of %d once" % (key, [d["stream"] for d in asked], key[2][2]))
    return rows


def limited(out):
    """The arm-rounds a speed limit voids: the block voids the arm's round, so both checkpoints of it."""
    void = set()
    with open(out + "/therm.txt") as f:
        for line in f:
            tag, _, code = line.split()
            r, _, arm = tag.split("-")
            if code != "0":
                void.add((arm, int(r[1:])))
    return void


def breach(d):
    """Why a request breaks a condition of the block, or None."""
    if d.get("error") is not None:
        return "request failed: " + d["error"][:160].replace("\n", " ")
    use = d.get("usage")
    if d.get("status") != 200 or not use or not d.get("done"):
        return "no complete reply (status %s)" % d.get("status")
    if use["completion_tokens"] != NEW or d.get("finish") != "length":
        return "%s new tokens, finish %s" % (use["completion_tokens"], d.get("finish"))
    cached = (use.get("prompt_tokens_details") or {}).get("cached_tokens") or use.get("cached_tokens") or 0
    if cached:
        return "%d prompt tokens reused" % cached
    if d["chunks"] < 2:
        return "%d chunks carried text, so there is no decode rate" % d["chunks"]
    return None


def figures(asked):
    """The round's figures of one cell, and its slowest stream's decode rate."""
    ttft = [(d["chunk_ns"][0] - d["sent_ns"]) / 1e6 for d in asked]
    rate = [(d["usage"]["completion_tokens"] - 1) / ((d["chunk_ns"][-1] - d["chunk_ns"][0]) / 1e9) for d in asked]
    made = sum(d["usage"]["completion_tokens"] for d in asked)
    last = max(d["chunk_ns"][-1] for d in asked) / 1e9  # times count from the first request's send
    return (statistics.median(ttft), statistics.mean(rate), made / last), min(rate)


def interval(ratios, seed):
    rng = random.Random(seed)
    n = len(ratios)
    medians = sorted(statistics.median(ratios[int(rng.random() * n)] for _ in range(n)) for _ in range(RESAMPLES))
    return medians[int(0.025 * RESAMPLES)], medians[int(0.975 * RESAMPLES) - 1]


def verdict(low, high):
    return "WIN" if low > 1 else "LOSS" if high < 1 else "PARITY"


def common(a, b):
    """Characters in common, one leading space aside: mlx-lm and oMLX drop it from a reply and we do not."""
    a, b = a.removeprefix(" "), b.removeprefix(" ")
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def engine_counts(out, rows):
    """What each om-server of PR-INF-1-M1b said of itself when it stopped. An arm that ran as another is a broken file."""
    print("== engine counts at stop, om-server's arms")
    for r, q, arm in sorted({(key[1], key[2][0], key[0]) for key in rows if key[0] in ("before", "after", "nooverlap")}):
        path = "%s/servers/r%d-%s-%s.log" % (out, r, q, arm)
        text = ""
        if os.path.exists(path):
            with open(path) as f:
                text = f.read()
        ahead = re.search(r"steps enqueued ahead: overlap=(\w+) enqueued=(\d+) used=(\d+) dropped=(\d+)", text)
        shared = re.search(r"several sequences in one pass: passes=(\d+) rows=(\d+)", text)
        name = "r%d %s %s" % (r, q, arm)
        if "om-server: run: steps=" not in text:
            print("%s: no counts, the server did not stop in order" % name)
        elif arm == "before":
            if ahead or shared:
                stop("%s: a server of the old commit printed counts it does not have" % name)
        elif not ahead or not shared or ahead[1] != ("on" if arm == "after" else "off"):
            stop("%s: the server's overlap is not its arm's" % name)
        else:
            print("%s: overlap %s, early steps %s enqueued, %s used, %s dropped; %s shared passes, %s rows" % (
                name, *ahead.groups(), *shared.groups()))


def same_text(good, pairs):
    """Replies that must be equal byte for byte: a difference is a defect of the build and voids nothing."""
    print("== replies that must be equal")
    for a, b in pairs:
        asked = wrong = 0
        for (arm, r, cell), mine in sorted(good.items()):
            if arm != a or (b, r, cell) not in good:
                continue
            for x, y in zip(mine, good[b, r, cell]):
                asked += 1
                if x["text"] != y["text"]:
                    wrong += 1
                    print("DEFECT %s %d bytes x%d round %d stream %d: %s and %s part after %d characters" % (
                        *cell, r, x["stream"], a, b, len(os.path.commonprefix([x["text"], y["text"]]))))
        print("%s against %s: %d of %d replies equal" % (a, b, asked - wrong, asked))


def main(out, block="m1"):
    arms, judged, seed, equal = BLOCKS[block]
    rows, hot = load(out, arms), limited(out)
    dry = all("chunk_ns" not in d for asked in rows.values() for d in asked)
    if not dry and any("chunk_ns" not in d for asked in rows.values() for d in asked):
        stop("some requests hold times and some do not")
    rounds = 1 if dry else ROUNDS
    print("== conditions: every cell and round that does not stand")
    good, void = {}, 0
    for cell in CELLS:
        for r in range(rounds):
            why = {}
            for arm in arms:
                asked = rows.get((arm, r, cell))
                if asked is None:
                    why[arm] = "not run"
                    continue
                broken = [(d["stream"], b) for d in asked if (b := breach(d))]
                if broken:
                    why[arm] = "; ".join("stream %d: %s" % b for b in broken)
                elif (arm, r) in hot:
                    why[arm] = "a speed limit was reported after this arm's round"
            counts = {arm: [d["usage"]["prompt_tokens"] for d in rows[arm, r, cell]] for arm in arms if arm not in why}
            if len({tuple(c) for c in counts.values()}) > 1:
                for arm in counts:
                    why[arm] = "prompt token counts differ between arms: %s" % counts
            for arm in arms:
                if arm in why:
                    void += 1
                    print("VOID %s %d bytes x%d round %d %s: %s" % (*cell, r, arm, why[arm]))
                else:
                    good[arm, r, cell] = rows[arm, r, cell]
    print("%d of %d cell-rounds stand" % (len(good), len(good) + void))
    with open(out + "/apps.txt") as f:
        apps = dict(line.rstrip("\n").split(" ", 1) for line in f)
    print("apps open: %s" % ("the same for every arm" if len(set(apps.values())) == 1 else "NOT THE SAME: %s" % apps))
    print("== greedy text: characters in common with mlx-lm's, round 0, by stream")
    for cell in CELLS:
        for arm in (a for a in arms if a != "mlxlm"):
            a, b = good.get((arm, 0, cell)), good.get(("mlxlm", 0, cell))
            if a and b:
                print("%s %d bytes x%d %s: %s" % (*cell, arm, " ".join(
                    "%d/%d" % (common(x["text"], y["text"]), len(y["text"].removeprefix(" "))) for x, y in zip(a, b))))
    print("== pieces: text chunks a request of 256 tokens came in, fewest to most; characters in the first, most")
    for arm in arms:
        asked = [d for key, rs in good.items() if key[0] == arm for d in rs]
        if asked:
            print("%s: %d to %d pieces; first piece up to %d characters" % (
                arm, min(d["chunks"] for d in asked), max(d["chunks"] for d in asked),
                max(d["chunk_chars"][0] for d in asked)))
    if equal:
        same_text(good, equal)
        engine_counts(out, rows)
    if dry:
        print("dry run: no time was kept, so there is no figure and no verdict")
        return
    print("== figures: median over rounds (lowest to highest)")
    made = {key: figures(asked) for key, asked in good.items()}
    for cell in CELLS:
        for arm in arms:
            have = [made[arm, r, cell] for r in range(rounds) if (arm, r, cell) in made]
            if not have:
                print("%s %d bytes x%d %s: no round stands" % (*cell, arm))
                continue
            parts = []
            for m, name in enumerate(METRICS):
                v = [f[m] for f, _ in have]
                parts.append("%s %.2f (%.2f to %.2f)" % (name, statistics.median(v), min(v), max(v)))
            print("%s %d bytes x%d %s, %d rounds: %s; slowest stream %.2f tok/s" % (
                *cell, arm, len(have), "; ".join(parts), min(s for _, s in have)))
    print("== verdicts: median paired ratio, over 1 is better for %s; 95%% interval, %d resamples" % (
        "us" if block == "m1" else "the first arm named", RESAMPLES))
    tally = {}
    for ours, other in judged:
        for cell in CELLS:
            both = [r for r in range(rounds) if (ours, r, cell) in made and (other, r, cell) in made]
            if len(both) < ROUNDS:
                print("%s %d bytes x%d %s against %s: INCOMPLETE, %d of %d rounds, not judged" % (
                    *cell, ours, other, len(both), ROUNDS))
                continue
            for m, name in enumerate(METRICS):
                pairs = [(made[ours, r, cell][0][m], made[other, r, cell][0][m]) for r in both]
                ratios = [b / a if m == 0 else a / b for a, b in pairs]  # for a time, less is better
                low, high = interval(ratios, seed)
                middle, each = statistics.median(ratios), ""
                if block in BANDED:
                    inside = BAND[0] <= middle <= BAND[1]
                    each = "%s; by round %s" % (", in the band" if inside else "", " ".join("%.3f" % x for x in ratios))
                    key = (ours, other, verdict(low, high) + (" in the band" if inside else ""))
                    tally[key] = tally.get(key, 0) + 1
                print("%s %d bytes x%d %s against %s, %s: %.3f [%.3f, %.3f] %s%s" % (
                    *cell, ours, other, name, middle, low, high, verdict(low, high), each))
    if block in BANDED:
        print("== verdicts counted: %d of %d; one in the band decides no packet" % (
            sum(tally.values()), len(judged) * len(CELLS) * len(METRICS)))
        for (ours, other, what), n in sorted(tally.items()):
            print("%s against %s: %d %s" % (ours, other, n, what))


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or sys.argv[2:] not in ([], ["m1"], ["m1b"], ["m1c"], ["m1d"]):
        stop("usage: inf1_read.py <out dir> [m1|m1b|m1c|m1d]")
    main(*sys.argv[1:])
