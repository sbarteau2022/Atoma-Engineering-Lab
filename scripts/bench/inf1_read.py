# Provenance: written in this repository for packet S-6 (PR-INF-1-M1), 2026-12-16. Consumer: ONE_MIND.md's S-6 row.
"""Reads a sitting of scripts/bench/inf1_m1.sh and prints the conditions, the cells and G-STAT's verdicts.

    python3 -I scripts/bench/inf1_read.py <out dir>

Exit 0 when the files could be read, whatever they say; a broken or missing line is exit 1 and names itself. Files of
a dry run hold no times: the conditions are read and no figure is made.
"""
import json
import random
import statistics
import sys

ARMS = ("ours", "mlxlm", "omlx")
CELLS = [(q, size, n) for q in ("8bit", "4bit") for size in (4000, 16000) for n in (1, 2, 4)]
METRICS = ("ttft ms", "decode tok/s", "aggregate tok/s")
NEW, ROUNDS, RESAMPLES, SEED = 256, 5, 10000, 20261215


def stop(why):
    print("inf1_read: " + why, file=sys.stderr)
    raise SystemExit(1)


def load(out):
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
            if arm != d["arm"] or arm not in ARMS or key[2] not in CELLS:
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


def interval(ratios):
    rng = random.Random(SEED)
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


def main(out):
    rows, hot = load(out), limited(out)
    dry = all("chunk_ns" not in d for asked in rows.values() for d in asked)
    if not dry and any("chunk_ns" not in d for asked in rows.values() for d in asked):
        stop("some requests hold times and some do not")
    rounds = 1 if dry else ROUNDS
    print("== conditions: every cell and round that does not stand")
    good, void = {}, 0
    for cell in CELLS:
        for r in range(rounds):
            why = {}
            for arm in ARMS:
                asked = rows.get((arm, r, cell))
                if asked is None:
                    why[arm] = "not run"
                    continue
                broken = [(d["stream"], b) for d in asked if (b := breach(d))]
                if broken:
                    why[arm] = "; ".join("stream %d: %s" % b for b in broken)
                elif (arm, r) in hot:
                    why[arm] = "a speed limit was reported after this arm's round"
            counts = {arm: [d["usage"]["prompt_tokens"] for d in rows[arm, r, cell]] for arm in ARMS if arm not in why}
            if len({tuple(c) for c in counts.values()}) > 1:
                for arm in counts:
                    why[arm] = "prompt token counts differ between arms: %s" % counts
            for arm in ARMS:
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
        for arm in ("ours", "omlx"):
            a, b = good.get((arm, 0, cell)), good.get(("mlxlm", 0, cell))
            if a and b:
                print("%s %d bytes x%d %s: %s" % (*cell, arm, " ".join(
                    "%d/%d" % (common(x["text"], y["text"]), len(y["text"].removeprefix(" "))) for x, y in zip(a, b))))
    print("== pieces: text chunks a request of 256 tokens came in, fewest to most; characters in the first, most")
    for arm in ARMS:
        asked = [d for key, rs in good.items() if key[0] == arm for d in rs]
        if asked:
            print("%s: %d to %d pieces; first piece up to %d characters" % (
                arm, min(d["chunks"] for d in asked), max(d["chunks"] for d in asked),
                max(d["chunk_chars"][0] for d in asked)))
    if dry:
        print("dry run: no time was kept, so there is no figure and no verdict")
        return
    print("== figures: median over rounds (lowest to highest)")
    made = {key: figures(asked) for key, asked in good.items()}
    for cell in CELLS:
        for arm in ARMS:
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
    print("== verdicts: median paired ratio, over 1 is better for us; 95%% interval, %d resamples" % RESAMPLES)
    for other in ("mlxlm", "omlx"):
        for cell in CELLS:
            both = [r for r in range(rounds) if ("ours", r, cell) in made and (other, r, cell) in made]
            if len(both) < ROUNDS:
                print("%s %d bytes x%d ours against %s: INCOMPLETE, %d of %d rounds, not judged" % (
                    *cell, other, len(both), ROUNDS))
                continue
            for m, name in enumerate(METRICS):
                pairs = [(made["ours", r, cell][0][m], made[other, r, cell][0][m]) for r in both]
                ratios = [b / a if m == 0 else a / b for a, b in pairs]  # for a time, less is better
                low, high = interval(ratios)
                print("%s %d bytes x%d ours against %s, %s: %.3f [%.3f, %.3f] %s" % (
                    *cell, other, name, statistics.median(ratios), low, high, verdict(low, high)))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        stop("usage: inf1_read.py <out dir>")
    main(sys.argv[1])
