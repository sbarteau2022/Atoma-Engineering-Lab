# Provenance: written in this repository for stage OFF (PR-OFF-1), 2026-12-22, engine thread, on the pattern of
# scripts/bench/gdn_replay_read.py. Consumers: scripts/bench/off_restore.sh, scripts/bench/tests/test_off_restore_read.sh.
"""The reader of PR-OFF-1 (ONE_MIND.md §6). Every figure is derived here from the records off_restore_run.py wrote and
the decision lines it kept beside them (`om-server decisions` of each round's verified run); nothing the runner
printed is a verdict.

    python3 -I scripts/bench/off_restore_read.py <record> [<record> ...]     one record per checkpoint

Per round, from the decision lines: A is the first request queued, B the last; the load phase is everything after A
finished and before B was queued. A round is VOID (and read no further) when the load phase evicted nothing, when in
arm R B restored nothing and its hit is the cell's restored depth (A's deepest checkpoint stayed resident), when in
arm C B's hit is not below the cell's restored depth (A's deepest stayed resident), or when its hit differs from the
cell's first non-VOID round in the same arm. H-OFF-0 fails on: an arm-R round that restored for B other than exactly
one checkpoint, or a checkpoint not evicted in its load phase and spilled; an arm-R round whose hit is below the
restored depth with no restore; a failed verify-run; B's hit in the decisions differing from the reply's; B's arm-R
tokens differing from the no-reuse run's; (revision 3) a page restored for B that the run never spilled. Arm C's
tokens differing from the no-reuse run are reported as a G-DAG-1 finding, not an OFF failure. An eviction is either
kind: a snapshot-slot eviction (`evicted_snapshots`) or a page eviction (`evicted_pages`, revision 3: a page run and
its checkpoint spill when their page is evicted). When no round is read (every round VOID), H-OFF-0 is INCONCLUSIVE,
never HOLDS: the 6cd7de00 dry run printed HOLDS over zero rounds.

Exit 0: every record is whole and the lines are printed. Exit 1: a record or its decision lines are malformed.
"""
import os
import statistics
import sys

PREFIXES = (128, 512, 1024)
ARMS = ("R", "C")
ROUNDS = 20
VOID_SPREAD = 1.25
MIN_CELLS = 4  # of 6 (2 checkpoints x 3 prefixes), else H-OFF-1 INCONCLUSIVE
H1 = {128: 1.0, 512: 0.5, 1024: 0.5}
H2_NS = 15_000_000
HEAD = ("checkpoint_label", "weights_digest", "commit", "server_sha256", "ids_sha256", "rounds", "max_running",
        "context", "loads", "load_tokens", "suffix", "new")


def fail(msg):
    print(f"off_restore_read: {msg}", file=sys.stderr)
    sys.exit(1)


def ints(x, where, what):
    if x == "-":
        return []
    try:
        v = [int(t) for t in x.split(",")]
    except ValueError:
        fail(f"{where}: {what} is not a list of integers ({x[:40]})")
    if any(t < 0 for t in v):
        fail(f"{where}: {what} holds a negative number")
    return v


def read_decisions(path):
    try:
        lines = open(path, encoding="ascii").read().split("\n")
    except (OSError, UnicodeDecodeError) as e:
        fail(f"{path}: {e}")
    if lines[-1] != "" or not lines[0].startswith("manifest="):
        fail(f"{path}: not a whole `om-server decisions` text")
    out = []
    for n, line in enumerate(lines[1:-1], 2):
        w = line.split(" ")
        kv = {}
        for t in w[1:]:
            if "=" in t:
                k, v = t.split("=", 1)
                kv[k] = v
            elif w[0] == "evicted_snapshots":
                kv["hashes"] = t
            else:
                fail(f"{path}:{n}: an unexpected word ({t})")
        out.append((w[0], kv))
    return out


def judge_round(dec, where):
    """Facts of one round from its decision lines."""
    queued = [kv["request"] for k, kv in dec if k == "queued"]
    if len(queued) < 2:
        fail(f"{where}: fewer than two requests queued")
    a, b = queued[0], queued[-1]
    try:
        a_end = next(i for i, (k, kv) in enumerate(dec) if k == "finished" and kv["request"] == a)
        b_q = next(i for i, (k, kv) in enumerate(dec) if k == "queued" and kv["request"] == b)
    except StopIteration:
        fail(f"{where}: A never finished or B was never queued")
    if a_end > b_q:
        fail(f"{where}: B was queued before A finished")
    evicted = set()
    for k, kv in dec[a_end:b_q]:
        if k == "evicted_snapshots" and kv.get("hashes"):
            evicted |= set(kv["hashes"].split(","))
        if k == "evicted_pages" and kv.get("victims"):
            evicted |= set(kv["victims"].split(","))
    spilled = {kv["hash"] for k, kv in dec if k == "spilled"}
    restored = [kv["hash"] for k, kv in dec if k == "restored" and kv["request"] == b]
    page_spilled = {kv["hash"] for k, kv in dec if k == "page_spilled"}
    page_restored = [kv["hash"] for k, kv in dec if k == "page_restored" and kv["request"] == b]
    hits = [int(kv["hit_tokens"]) for k, kv in dec if k == "admitted" and kv["request"] == b]
    if len(hits) != 1:
        fail(f"{where}: B was admitted {len(hits)} times")
    return {"evicted": evicted, "spilled": spilled, "restored": restored, "hit": hits[0],
            "page_spilled": page_spilled, "page_restored": page_restored}


def read(path):
    try:
        lines = open(path, encoding="ascii").read().split("\n")
    except (OSError, UnicodeDecodeError) as e:
        fail(f"{path}: {e}")
    if lines[-1] != "" or len(lines) < 3:
        fail(f"{path}: not a whole record (no final newline)")
    lines.pop()
    if lines[0] not in ("PR-OFF-1 run", "PR-OFF-1 dry"):
        fail(f"{path}: first line is not a PR-OFF-1 record")
    dry = lines[0].endswith("dry")
    head, rounds, noreuse, end = {}, {}, {}, None
    base = os.path.dirname(path)
    for n, line in enumerate(lines[1:], 2):
        w = line.split(" ")
        where = f"{path}:{n}"
        if end is not None:
            fail(f"{where}: text after the end line")
        if w[0] == "round":
            if len(w) != 20 or [w[i] for i in (4, 6, 8, 10, 12, 14, 16, 18)] != [
                    "ttft_ns", "hit", "tokens", "verify", "points_bytes", "spill_ns", "restore_ns", "decisions"]:
                fail(f"{where}: a round line is not the runner's")
            try:
                P, rnd = int(w[1]), int(w[2])
            except ValueError:
                fail(f"{where}: P or round is not a number")
            arm = w[3]
            if P not in PREFIXES or arm not in ARMS:
                fail(f"{where}: an unexpected cell ({P} {arm})")
            key = (P, rnd, arm)
            if key in rounds:
                fail(f"{where}: a repeated round {key}")
            timed = not dry and rnd > 0
            if (w[5] == "-") == timed:
                fail(f"{where}: a {'timed' if timed else 'warm-up or dry'} round {'lacks' if timed else 'holds'} a time")
            if w[11] not in ("ok", "fail", "-") or (w[11] == "-") != (arm == "C"):
                fail(f"{where}: verify is {w[11]} in arm {arm}")
            r = {
                "ttft": int(w[5]) if timed else None,
                "hit": int(w[7]),
                "tokens": ints(w[9], where, "tokens"),
                "verify": w[11],
                "bytes": int(w[13]),
                "spill": ints(w[15], where, "spill_ns"),
                "restore": ints(w[17], where, "restore_ns"),
            }
            r.update(judge_round(read_decisions(os.path.join(base, os.path.basename(path)[:-4] + ".decisions", w[19])),
                                 f"{where} ({w[19]})"))
            if r["hit"] != int(w[7]):
                fail(f"{where}: B's hit in the decision log ({r['hit']}) is not the reply's ({w[7]})")
            rounds[key] = r
        elif w[0] == "noreuse":
            if len(w) != 4 or w[2] != "tokens" or int(w[1]) not in PREFIXES or int(w[1]) in noreuse:
                fail(f"{where}: a malformed or repeated noreuse line")
            noreuse[int(w[1])] = ints(w[3], where, "tokens")
        elif w[0] == "end":
            if len(w) != 2 or not w[1].isdigit():
                fail(f"{where}: a malformed end line")
            end = int(w[1])
        elif w[0] in HEAD and w[0] not in head and len(w) == 2:
            head[w[0]] = w[1]
        else:
            fail(f"{where}: an unknown or repeated line ({w[0]})")
    if end is None:
        fail(f"{path}: no end line")
    for k in HEAD:
        if k not in head:
            fail(f"{path}: no {k} line")
    n_rounds = int(head["rounds"])
    if dry != (n_rounds == 0) or (not dry and n_rounds != ROUNDS):
        fail(f"{path}: rounds {n_rounds} does not fit a {'dry' if dry else 'run'} record")
    want = {(P, r, arm) for P in PREFIXES for r in range(n_rounds + 1) for arm in ARMS}
    if set(rounds) != want:
        fail(f"{path}: rounds missing: {sorted(want - set(rounds))[:4]}")
    if set(noreuse) != set(PREFIXES):
        fail(f"{path}: a noreuse line is missing")
    if end != len(rounds) + len(noreuse):
        fail(f"{path}: the end line counts {end}, the record holds {len(rounds) + len(noreuse)}")
    return head, dry, n_rounds, rounds, noreuse


def quartiles(xs):
    q = statistics.quantiles(xs, n=4, method="inclusive")
    return q[0], statistics.median(xs), q[2]


def main(paths):
    if not paths:
        fail("usage: off_restore_read.py <record> [<record> ...]")
    labels, out, h0_bad, gdag, void_rounds, read_rounds = set(), [], [], [], 0, 0
    cells, any_run = [], False
    for path in paths:
        head, dry, n_rounds, rounds, noreuse = read(path)
        label = head["checkpoint_label"]
        if label in labels:
            fail(f"{path}: checkpoint {label} read twice")
        labels.add(label)
        any_run |= not dry
        for P in PREFIXES:
            depth = next((rounds[(P, r, "R")]["hit"] for r in range(n_rounds + 1) if rounds[(P, r, "R")]["restored"]),
                         None)
            ok = {arm: [] for arm in ARMS}
            first = {}
            for r in range(n_rounds + 1):
                for arm in ARMS:
                    x = rounds[(P, r, arm)]
                    tag = f"{label} P={P} round {r} {arm}"
                    if not x["evicted"]:
                        void_rounds += 1
                        continue
                    if arm == "R":
                        if x["verify"] != "ok":
                            h0_bad.append(f"{tag}: verify-run failed")
                        if not x["restored"]:
                            if depth is None or x["hit"] >= depth:
                                void_rounds += 1
                                continue
                            h0_bad.append(f"{tag}: hit {x['hit']} below the restored depth {depth} with no restore")
                            continue
                        if len(x["restored"]) != 1:
                            h0_bad.append(f"{tag}: {len(x['restored'])} restores for B")
                        h = x["restored"][0]
                        if h not in x["evicted"] or h not in x["spilled"]:
                            h0_bad.append(f"{tag}: B restored a checkpoint not evicted in the load phase and spilled")
                        lost = [p for p in x["page_restored"] if p not in x["page_spilled"]]
                        if lost:
                            h0_bad.append(f"{tag}: B restored {len(lost)} page(s) the run never spilled")
                        if x["tokens"] != noreuse[P]:
                            h0_bad.append(f"{tag}: B's tokens differ from the no-reuse run")
                    else:
                        if depth is None or x["hit"] >= depth:
                            void_rounds += 1
                            continue
                        if x["tokens"] != noreuse[P]:
                            gdag.append(f"{tag}: arm C's tokens differ from the no-reuse run (hit {x['hit']})")
                    if first.setdefault(arm, x["hit"]) != x["hit"]:
                        void_rounds += 1
                        continue
                    read_rounds += 1
                    if r > 0:
                        ok[arm].append(x)
            if dry:
                out.append(f"{label} P={P}: dry; restored depth {depth}; arm R read {'R' in first}; "
                           f"arm C read {'C' in first}")
                continue
            cells.append((label, P, ok, depth))
    h0_none = not h0_bad and read_rounds == 0
    if h0_bad:
        print("H-OFF-0 FAILS: " + "; ".join(h0_bad))
    elif h0_none:
        print("H-OFF-0 INCONCLUSIVE: no round was read (every round VOID)")
    else:
        print("H-OFF-0 HOLDS: every read arm-R round restored exactly the evicted, spilled checkpoint for B, its "
              "record replays, and B's tokens equal the no-reuse run's")
    for g in gdag:
        print("G-DAG-1 FINDING: " + g)
    print(f"VOID rounds: {void_rounds}; read rounds: {read_rounds}")
    print("Label: F_NOCACHE read, fsync (no F_FULLFSYNC: no durability claim)")
    if not any_run:
        print("\n".join(out))
        return
    timed, h1_bad, h2_bad = 0, [], []
    for label, P, ok, depth in cells:
        if any(len(ok[arm]) < 4 for arm in ARMS):
            out.append(f"{label} P={P}: VOID (fewer than 4 timed rounds in an arm)")
            continue
        q = {arm: quartiles([x["ttft"] for x in ok[arm]]) for arm in ARMS}
        void = any(q[arm][2] > VOID_SPREAD * q[arm][0] for arm in ARMS)
        t = q["R"][1] / q["C"][1]
        spills = [n for x in ok["R"] for n in x["spill"]]
        restores = [n for x in ok["R"] for n in x["restore"]]
        sp = statistics.median(spills) if spills else None
        peak = max(x["bytes"] for x in ok["R"])
        ms = lambda v: f"{v[1] / 1e6:.2f} ({v[0] / 1e6:.2f}-{v[2] / 1e6:.2f})"
        out.append(f"{label} P={P}: depth {depth} | R ttft ms {ms(q['R'])} | C ttft ms {ms(q['C'])} | t {t:.3f}"
                   f"{' VOID' if void else ''} | spill ms median {sp / 1e6 if sp else float('nan'):.2f} | restore ms "
                   f"median {statistics.median(restores) / 1e6 if restores else float('nan'):.2f} | peak disk MB "
                   f"{peak / 1e6:.1f}")
        if sp is None or sp > H2_NS:
            h2_bad.append(f"{label} P={P} spill median {sp}")
        if not void:
            timed += 1
            if t > H1[P]:
                h1_bad.append(f"{label} P={P} t={t:.3f}")
    print("\n".join(out))
    inconclusive = timed < MIN_CELLS
    if inconclusive:
        print(f"H-OFF-1 INCONCLUSIVE: {timed} of 6 cells timed, fewer than {MIN_CELLS}")
    else:
        print("H-OFF-1 " + ("HOLDS" if not h1_bad else "FAILS: " + "; ".join(h1_bad)))
    print("H-OFF-2 " + ("HOLDS" if not h2_bad else "FAILS: " + "; ".join(h2_bad)))
    if h0_bad:
        print("DECISION: stage OFF stays off and the cause is found first")
    elif inconclusive or h0_none:
        print("DECISION: INCONCLUSIVE; repeat under these conditions")
    elif not h1_bad and not h2_bad:
        print("DECISION: --restore-points becomes the MLX default whenever the prefix DAG is on, at "
              "<run dir>.restore, and only after the cap is built")
    elif not h1_bad:
        print("DECISION: it stays opt-in and the spill moves off the step's critical path before it is reconsidered")
    else:
        print("DECISION: it stays opt-in for memory-bound runs only, the record giving the price")


if __name__ == "__main__":
    main(sys.argv[1:])
