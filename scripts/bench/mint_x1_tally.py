#!/usr/bin/env python3
# Provenance: written in this repository for PR-DISTILL-X1 (ONE_MIND.md section 6), 2026-12-29.
"""The tally of a folder scripts/bench/mint_x1.sh wrote: counts and digests, and no word a model wrote.

    mint_x1_tally.py OUT

It reads, under OUT: MODE.txt, RUNS.out, RUNDIRS.txt, tasks/, each run folder's run.txt and enrol/receipt.txt (and
its judge's run.txt), each work run's verify.txt, second/NAME/enrol/receipt.txt, atoms-mind*/, cite-check-mind*.txt,
record/ and record-ROLE.txt. It prints the tally and writes nothing. A file a run did not leave is tallied as absent;
a file that is there and does not read as its format says stops the tally with the file's name.
"""
import hashlib
import pathlib
import sys

KINDS = ("verified-result", "invariant", "failure-with-reason", "sourced-statement")
COUNTS = ("turns", "calls", "untyped", "tokens", "exchanges", "judge-tokens", "cited", "refused", "repeated",
          "supported", "unsupported", "unjudged") + KINDS + ("minted",)


def fail(why):
    sys.exit(f"mint_x1_tally: {why}")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summary(path):
    """A run's run.txt as the numbers the tally takes from it, or None when the run left none."""
    if not path.is_file():
        return None
    got = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition(": ")
        if sep and key not in got:
            got[key] = value.split(" ")[0]
    try:
        return {"outcome": got["outcome"], "turns": int(got["turns"]), "calls": int(got["tool_calls"]),
                "untyped": int(got["untyped_calls"]), "tokens": int(got["tokens_reported"]),
                "exchanges": int(got["http_exchanges"])}
    except (KeyError, ValueError) as e:
        fail(f"{path}: not a run's summary ({e})")


def receipt(path):
    """An enrolment receipt (`om-enrol 1` or `om-enrol 2`) as counts, verdicts by item and atom digests."""
    if not path.is_file():
        return None
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0] not in ("om-enrol 1", "om-enrol 2"):
        fail(f"{path}: not an enrolment receipt")
    r = {"sha256": sha256(path), "cited": 0, "refused": 0, "repeated": 0, "supported": 0, "unsupported": 0,
         "unjudged": 0, "minted": None, "verdicts": {}, "atoms": [], **{k: 0 for k in KINDS}}
    try:
        for line in lines[1:]:
            w = line.split(" ")
            if w[0] == "citations":
                r["cited"], r["refused"], r["repeated"] = int(w[2]), int(w[4]), int(w[6])
            elif w[0] == "verdicts":
                r["supported"], r["unsupported"], r["unjudged"] = int(w[2]), int(w[4]), int(w[6])
            elif w[0] == "cited":
                r["verdicts"][int(w[1])] = w[w.index("verdict") + 1]
            elif w[0] == "atom":
                r["atoms"].append((w[1], w[2]))
            elif w[0] == "count":
                r[w[1]] = int(w[2])
            elif w[0] == "minted":
                r["minted"] = int(w[1])
    except (IndexError, ValueError, KeyError) as e:
        fail(f"{path}: a line that is not the receipt's ({e})")
    if r["minted"] is None:
        fail(f"{path}: no `minted` line")
    return r


def atoms(folder):
    """An exported mind: (number of atoms, digest of atoms.txt, the statements of its sourced statements)."""
    listing = folder / "atoms.txt"
    if not listing.is_file():
        return None
    ids = [line.split(" ")[1] for line in listing.read_text(encoding="utf-8").splitlines() if line]
    statements = []
    for i in ids:
        raw = (folder / f"{i}.txt").read_bytes()
        head, _, rest = raw.partition(b"\n")
        if head != b"om-atom 1 sourced-statement":
            continue
        field, _, rest = rest.partition(b"\n")
        name = field.split(b" ")
        if name[:2] != [b"field", b"statement"]:
            fail(f"{folder / i}.txt: the first field is not the statement")
        statements.append(rest[: int(name[2])])
    return len(ids), sha256(listing), statements


def main():
    if len(sys.argv) != 2:
        fail("usage: mint_x1_tally.py OUT")
    out = pathlib.Path(sys.argv[1])
    mode = (out / "MODE.txt").read_text(encoding="utf-8").splitlines()
    print("om-mint-x1-tally 1")
    for line in mode:
        if not line.startswith("library "):  # a path on the machine that ran it
            print(line)
    models = mode[1].split(" ")
    exits = {}
    for line in (out / "RUNS.out").read_text(encoding="utf-8").splitlines():
        kind, name, _, code = line.split(" ")
        exits[(kind, name)] = code

    total = {}
    payloads, second = [], {k: 0 for k in ("runs", "statements", "both", "judge-only", "judge-yes-reader-silent",
                                             "reader-only", "neither", "reader-tokens")}
    for line in (out / "RUNDIRS.txt").read_text(encoding="utf-8").splitlines():
        kind, name, rel = line.split(" ")
        run = out / rel
        s, r = summary(run / "run.txt"), receipt(run / "enrol" / "receipt.txt")
        judge = summary(run / "judge" / "run" / "run.txt")
        row = dict(s or {"outcome": "none", "turns": 0, "calls": 0, "untyped": 0, "tokens": 0, "exchanges": 0})
        row["judge-tokens"] = judge["tokens"] if judge else 0
        for k in COUNTS[6:]:
            row[k] = r[k] if r else 0
        t = total.setdefault(kind, {**{k: 0 for k in COUNTS}, "runs": 0, "finished": 0, "enrolled": 0,
                                    "with-supported": 0, "checks-passed": 0})
        t["runs"] += 1
        t["finished"] += row["outcome"] == "Finished"
        t["enrolled"] += r is not None
        t["with-supported"] += row["supported"] > 0
        for k in COUNTS:
            t[k] += row[k]
        words = [f"run {kind} {name} exit {exits.get((kind, name.split('.')[0]), 'none')}",
                 f"outcome {row['outcome']}"] + [f"{k} {row[k]}" for k in COUNTS]
        words.append(f"receipt {r['sha256'] if r else 'none'}")
        if kind == "work":
            verify = run.parent / "verify.txt"
            check = verify.read_text(encoding="utf-8").split(" ")[0] if verify.is_file() else "none"
            t["checks-passed"] += check == "PASS"
            words.append(f"check {check}")
        print(" ".join(words))
        if r:
            payloads += [digest for _, digest in r["atoms"]]
        again = receipt(out / "second" / name / "enrol" / "receipt.txt")
        if again is not None:
            if r is None or sorted(again["verdicts"]) != sorted(r["verdicts"]):
                fail(f"second/{name}: the second reading is not of the first run's statements")
            reader = summary(out / "second" / name / "run" / "judge" / "run" / "run.txt")
            second["runs"] += 1
            second["reader-tokens"] += reader["tokens"] if reader else 0
            for item, first in r["verdicts"].items():
                other = again["verdicts"][item]
                second["statements"] += 1
                if first == "supported":
                    second["both" if other == "supported" else
                           "judge-only" if other == "unsupported" else "judge-yes-reader-silent"] += 1
                elif other == "supported":
                    second["reader-only"] += 1
                else:
                    second["neither"] += 1

    for kind, t in total.items():
        keys = ("runs", "finished", "enrolled", "with-supported") + COUNTS + (("checks-passed",) if kind == "work" else ())
        print(f"activity {kind} " + " ".join(f"{k} {t[k]}" for k in keys))
    print(f"atoms minted {len(payloads)} distinct {len(set(payloads))}")
    print("second " + " ".join(f"{k} {v}" for k, v in second.items()))

    prompts = set()
    for p in sorted((out / "tasks").glob("*/prompts.txt")):
        prompts |= {line.strip().encode() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()}
    for mind in ("mind", "mind2"):
        got = atoms(out / f"atoms-{mind}")
        if got is None:
            print(f"{mind} none")
            continue
        n, digest, statements = got
        check = out / f"cite-check-{mind}.txt"
        checked = " ".join(check.read_text(encoding="utf-8").split("\n")[1:4]) if check.is_file() else "none"
        said = sum(s.strip() in prompts for s in statements)
        print(f"{mind} atoms {n} listing {digest} cite-check {checked} statements-that-are-a-prompt {said}")

    # What a reader of statements was sent: no request of its relay may name the first model or a paper of the runs.
    ids = set()
    for line in (out / "tasks" / "RUNS.txt").read_text(encoding="utf-8").splitlines()[1:]:
        ids |= {w.encode() for w in line.split(" ")[2:]}
    for role, name in (("teacher", models[1]), ("judge", models[3]), ("reader", models[5])):
        folder = out / "record" / role
        verify = out / f"record-{role}.txt"
        if not folder.is_dir():
            print(f"record {role} none")
            continue
        sent = sorted((folder / "exchanges").glob("*.forwarded.json"))
        words = [f"record {role} model {name} requests {len(sent)}"]
        if role != "teacher":
            bodies = [p.read_bytes() for p in sent]
            words.append(f"naming-the-first-model {sum(models[1].encode() in b for b in bodies)}")
            words.append(f"naming-a-paper {sum(any(i in b for i in ids) for b in bodies)}")
        text = verify.read_text(encoding="utf-8").splitlines() if verify.is_file() else []
        words += [l.replace(": ", " ").replace("(", "").replace(")", "").replace(",", "") for l in text
                  if l.startswith(("exchanges:", "head:"))]
        words.append("verify " + (text[-1] if text and text[-1] in ("PASS", "FAIL") else "none"))
        print(" ".join(words))


if __name__ == "__main__":
    main()
