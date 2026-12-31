#!/usr/bin/env python3
# Provenance: written in this repository for PR-DISTILL-X1 (ONE_MIND.md section 6), 2026-12-29.
"""What PR-DISTILL-X1 reads off a tally of scripts/bench/mint_x1.sh: each prediction with its inputs, the yields of
each activity, and the agreement of the two readings with its interval.

    mint_x1_measures.py TALLY.txt

It reads the one file and prints; it writes nothing and takes no option, so that nothing is chosen after a result.
Every line is counts of the tally or arithmetic on them. A prediction's line ends in `holds` or `falsified`, by the
rule the block froze; `pilot no` says the tally is not the pilot's (another mode, library or set of runs), and then
the lines are the same arithmetic on a tally that decides nothing.

The interval of the agreement share is the Wilson score interval at 95 %, two-sided (E. B. Wilson, "Probable
inference, the law of succession, and statistical inference", J. Am. Stat. Assoc. 22 (1927) 209-212). It treats
the statements as independent draws. They are not: one run cites several. So the interval is a floor on the
uncertainty, and no decision of the block reads it; the decisions read the share.
"""
import hashlib
import math
import pathlib
import statistics
import sys

# The pilot's library and runs (ONE_MIND.md, block PR-DISTILL-X1): a result counts only on these.
MANIFEST = "1a7dbd15f64e52dea8abf77df96dd8c350b8fc96866dccde363932374f876c06"
RUNS = "9a03af70f4ab53deef6b6728f8a3334648f0707b01c3ea66eae890c6243d69cd"


def fail(why):
    sys.exit(f"mint_x1_measures: {why}")


def pairs(words):
    """`k v k v ...` as a dict of whole numbers; a word that is no number stays a word."""
    if len(words) % 2:
        fail(f"a line that is not pairs: {' '.join(words)}")
    return {k: int(v) if v.isdigit() else v for k, v in zip(words[::2], words[1::2])}


def wilson(k, n, level=0.95):
    """The Wilson score interval of k successes in n draws."""
    z = statistics.NormalDist().inv_cdf(0.5 + level / 2)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def main():
    if len(sys.argv) != 2:
        fail("usage: mint_x1_measures.py TALLY.txt")
    raw = pathlib.Path(sys.argv[1]).read_bytes()
    lines = [line.split(" ") for line in raw.decode("utf-8").splitlines()]
    if not lines or lines[0] != ["om-mint-x1-tally", "2"]:
        fail("not a tally of version 2")
    head, activity, mind, rederive, record = {}, {}, {}, {}, {}
    minted = second = None
    for w in lines[1:]:
        if w[0] in ("om-mint-x1", "manifest", "runs"):
            head[w[0]] = w[2] if w[0] == "om-mint-x1" else w[1]
        elif w[0] == "activity":
            activity[w[1]] = pairs(w[2:])
        elif w[0] == "atoms":
            minted = pairs(w[1:])["minted"]
        elif w[0] == "second":
            second = pairs(w[1:])
        elif w[0] in ("mind", "mind2"):
            # `mind atoms N listing D cite-check atoms N sourced N stand N failed N statements-that-are-a-prompt N`
            if w[1] == "none":
                mind[w[0]] = None
            else:
                at = w.index("cite-check")
                mind[w[0]] = {"atoms": int(w[2]), "check": pairs(w[at + 1:]) if w[at + 1] == "atoms" else None}
        elif w[0] == "rederive":
            rederive[w[1]] = w[-1]
        elif w[0] == "record":
            record[w[1]] = None if w[2] == "none" else {"verify": w[-1], "words": w}
    if minted is None or second is None or "om-mint-x1" not in head:
        fail("the tally lacks its mode, `atoms` or `second` line")

    pilot = head["om-mint-x1"] == "live" and head.get("manifest") == MANIFEST and head.get("runs") == RUNS
    print(f"om-mint-x1-measures 1 of {hashlib.sha256(raw).hexdigest()}")
    print(f"pilot {'yes' if pilot else 'no'}")

    def total(key):
        return sum(a[key] for a in activity.values())

    # P1: the path holds. Each clause is one word, and P1 holds when every word is `ok`.
    def minded(name, want_atoms, want_sourced):
        m = mind.get(name)
        if m is None:
            return want_atoms == 0
        c = m["check"]
        return (m["atoms"] == want_atoms and c is not None and c["atoms"] == want_atoms
                and c["sourced"] == want_sourced and c["stand"] == want_sourced and c["failed"] == 0
                and c["statements-that-are-a-prompt"] == 0)

    def named(role):
        r = record.get(role)
        if r is None:
            return True
        w = r["words"]
        return all(w[w.index(k) + 1] == "0" for k in ("naming-the-first-model", "naming-a-paper"))

    def again(name):
        """The re-derived listing is the first one: `same`, or `none` when the mind holds no atom."""
        m = mind.get(name)
        return rederive.get(name) == ("none" if m is None or m["atoms"] == 0 else "same")

    readers = second["both"] + second["reader-only"]
    clauses = {
        "first-mind": minded("mind", minted, total("sourced-statement")),
        "second-mind": second["minted"] == readers and minded("mind2", readers, readers),
        "rederived": all(again(m) for m in ("mind", "mind2")),
        "records": all((record.get(r) or {}).get("verify") == "PASS" for r in ("teacher", "judge", "reader")),
        "unnamed": named("judge") and named("reader"),
    }
    said = " ".join(f"{k} {'ok' if v else 'NOT'}" for k, v in clauses.items())
    print(f"P1 {said} {'holds' if all(clauses.values()) else 'falsified'}")

    read, work, chat = (activity.get(k, {}) for k in ("read", "work", "chat"))
    k, n = read.get("with-supported", 0), read.get("runs", 0)
    print(f"P2 reading-runs-with-a-supported-statement {k} of {n} needs 10 {'holds' if k >= 10 else 'falsified'}")
    accepted, refused, supported = total("cited"), total("refused"), total("supported")
    print(f"P3 refused {refused} accepted {accepted} {'holds' if refused >= 1 and accepted >= 1 else 'falsified'}")
    print(f"P4 supported {supported} of accepted {accepted} "
          f"{'holds' if accepted and 2 * supported >= accepted else 'falsified'}")
    judged = second["both"] + second["judge-only"] + second["judge-yes-reader-silent"]
    both = second["both"]
    if judged:
        low, high = wilson(both, judged)
        share = f"share {both / judged:.4f} wilson-95 {low:.4f} {high:.4f}"
    else:
        share = "share none"
    print(f"P5 both {both} of judge-supported {judged} {share} under-30 {'yes' if judged < 30 else 'no'} "
          f"{'holds' if judged and 100 * both >= 80 * judged else 'falsified'}")
    done, with_result = work.get("finished-and-passed", 0), work.get("of-those-with-a-verified-result", 0)
    print(f"P6 finished-and-passed {done} of {work.get('runs', 0)} needs 3 of-those-with-a-verified-result "
          f"{with_result} checks-passed {work.get('checks-passed', 0)} "
          f"{'holds' if done >= 3 and with_result == done else 'falsified'}")
    sourced = chat.get("sourced-statement", 0)
    print(f"P7 chat-sourced-statements {sourced} {'holds' if sourced >= 1 else 'falsified'}")

    # The gate the report proposes for a fill, from the share (the block's Decision).
    if not judged:
        gate = "none-the-judge-supported-nothing"
    elif 100 * both >= 80 * judged:
        gate = "one-judge"
    elif 100 * both >= 50 * judged:
        gate = f"two-readers yield {both}"
    else:
        gate = "no-gate-of-models-alone"
    print(f"gate {gate}")

    # The yields. Tokens are the host's count for the activity's runs and the judge's for its readings.
    for kind, a in activity.items():
        tokens, atoms, runs = a["tokens"] + a["judge-tokens"], a["minted"], a["runs"]
        per_atom = f"{tokens / atoms:.1f}" if atoms else "none"
        print(f"yield {kind} runs {runs} atoms {atoms} atoms-a-run {atoms / runs:.3f} tokens {tokens} "
              f"tokens-an-atom {per_atom}")


if __name__ == "__main__":
    main()
