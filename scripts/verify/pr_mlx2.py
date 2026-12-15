"""PR-MLX-2 (ONE_MIND.md section 6): the arithmetic of the gates, the case file and the judge.

Provenance: written for this repository from the frozen block PR-MLX-2. No source repository
holds a counterpart. Consumers: sandbox/mlx-executor/parity/reference.py (mode mlx2) loads
`ref_position` and `gates_position` from this file, so the reference and the judge cannot
disagree on a formula; scripts/verify/test_pr_mlx2.py plants faults in it.

Python is the reference and the check only. Nothing here is inside the model boundary.

Subcommands (run with python -I -B):
  cases   <pr-mlx-1 reference.txt> <token_ids .u32> <out cases file>
  judge   <cases file> <label>-reference2.txt <reference f32 dir> <ours dir A> <ours dir B>
          <label> <out report>
  verdict <report> <report> [...]

Exit status of judge and verdict: 0 pass, 1 fail, 2 refused (an input is not what it claims).

The judgement states the sha256 of this file (`judge_sha256`). The verdict refuses unless the
two judgements state the same one, and unless each checkpoint's judgement states the weights
digest of that checkpoint (WEIGHTS_DIGEST), so a pass of one checkpoint cannot stand for another.

FILES (the contract between our runner, the reference and the judge)

cases file, text:
  PR-MLX-2 cases
  source_reference_sha256 <hex>      the PR-MLX-1 reference.txt the six old cases were read from
  source_ids_sha256 <hex>            the token id file the three new cases were cut from
  case <name> / ids <n> <id ...> / end        nine times, in the order of CASES

ours, one directory per run (A and B are the same plans run twice):
  <label>-ours.txt:
    PR-MLX-2 ours
    checkpoint_label <label>
    weights_digest <hex>
    setting <text>
    commit <hex>
    cases_sha256 <hex of the cases file>
    vocab <n>
    case <name> / fed32 <32 ids> / OURS_sha256 <hex> / end      nine times
    joint <name> JOINT_sha256 <hex>                               for p1-64 and chat-b02
  <label>-<case>.OURS.f32    33 rows of <vocab> little-endian float32. Row 0 is the last
                             position of the case; row j is the position after ours fed the
                             j-th id it chose. fed32[j] is the id chosen from row j.
  <label>-<case>.JOINT.f32   the same rows for the two cases stepped together in one plan.

reference, written by reference.py mlx2 after run A exists:
  <label>-reference2.txt and <label>-<case>.R32.f32 (33 rows, the float32 pass over the case
  followed by ours' 32 ids), and the two half-precision computations the bounds are taken from,
  <label>-<case>.S.f32 (token by token) and <label>-<case>.O.f32 (one pass), same layout. The
  judge recomputes e_mean and d of every position from the three files and refuses a reference
  text that states other figures; it also refuses a reference whose float32 pass did not return
  float32 (the line R32_output_dtype).

READINGS FIXED HERE, before any run of ours, where the block leaves a detail open:
  - Order of logits: larger first; equal values, lower id first.
  - "Our largest id" at rows 0 to 31 is the id ours fed next, and it must attain the row's
    maximum, otherwise the run is refused as not greedy. At row 32 it is the lowest id that
    attains the maximum.
  - "Among our ten largest": fewer than ten ids have a strictly larger logit in ours.
  - Means are exactly rounded sums (math.fsum) over float64 copies of the float32 values, so
    the figures do not depend on the machine or on the summation order of a library.
  - A logit of ours that is not finite refuses the run.
  - Gate 7 reads both runs: for A and for B the joint file must match the digest its run
    recorded, and each run's joint digest must equal that run's own solo digest. One run that
    differs sets the server width to 1.
  - A label is bound to the weights digest of evidence/weights/m1/ (R-012, om-weights-digest-v1)
    by a table in this file, checked by the verdict and not by the judge, which states the digest
    it was given and so can still judge a stand-in whose digest is "none".
"""
import hashlib
import math
import sys

import numpy as np

FED = 32
ROWS = FED + 1
TOP = 64
CASES = (
    "chat-b02", "chat-b04", "p1-64", "p1-256", "p1-1024", "one", "new-a", "new-b", "new-c",
)
NEW = {"new-a": (0, 128), "new-b": (4096, 4608), "new-c": (16384, 17408)}
JOINT = ("p1-64", "chat-b02")
IDS_SHA256 = "6ec4228365b877366cfb121c125a43f81806f3240884381f06afc97b216daeea"
# The weights digest of each checkpoint, as evidence/weights/m1/<label>-stdout.txt reads it
# (ONE_MIND.md R-012 and R-017). The verdict refuses a judgement of any other digest.
WEIGHTS_DIGEST = {
    "8bit": "7c337305ca5f3e0bd72b1e44a7e76d1d73052ffbfddb85e071b24c232c509d93",
    "4bit": "b4e3f20b0fa40db5736291506428343ad0c1ea2fb9a376472a8c6ef4d547e469",
}
# What str() of the float32 pass's output dtype reads in the reference's environment.
R32_DTYPE = "mlx.core.float32"


class Refused(Exception):
    """An input is not what it claims to be. The judge exits 2 and names it."""


def read_text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def write_text(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_rows(path, vocab):
    raw = np.fromfile(path, dtype="<f4")
    if raw.size != ROWS * vocab:
        raise Refused("%s holds %d values, expected %d" % (path, raw.size, ROWS * vocab))
    return raw.reshape(ROWS, vocab)


def order(row):
    """Ids by descending value; equal values, lower id first."""
    return np.argsort(-row.astype(np.float64), kind="stable")


def mean_abs(a, b):
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return math.fsum(diff.tolist()) / diff.size


def ref_position(r, s, o, top=TOP):
    """The quantities of one compared position, from the references alone.
    r: R32 row. s, o: B16's token-by-token and one-pass rows."""
    for name, row in (("R32", r), ("B16 stepwise", s), ("B16 one pass", o)):
        if not np.isfinite(row).all():
            raise Refused("a reference logit is not finite (%s)" % name)
    r64 = r.astype(np.float64)
    ordered = order(r)
    head = ordered[:top]
    e_mean = max(mean_abs(s, r), mean_abs(o, r))
    d = max(
        float(np.max(np.abs(s.astype(np.float64)[head] - r64[head]))),
        float(np.max(np.abs(o.astype(np.float64)[head] - r64[head]))),
    )
    out = decide(r, 4.0 * d, top)
    out["e_mean"] = e_mean
    out["d"] = d
    return out


def decide(r, m, top=TOP):
    """What R32 alone says of a position once the margin m is known."""
    r64 = r.astype(np.float64)
    ordered = order(r)
    first = int(ordered[0])
    gap = float(r64[first] - r64[int(ordered[1])])
    decided = gap > m
    if decided:
        candidates = [first]
    else:
        candidates = [int(i) for i in ordered if r64[first] - r64[int(i)] <= m]
    eleventh = float(r64[int(ordered[10])])
    must10 = [int(i) for i in ordered[:10] if r64[int(i)] - eleventh > m]
    return {
        "m": m, "top1": first, "top2": int(ordered[1]), "gap": gap, "decided": decided,
        "candidates": candidates, "must10": must10, "head": [int(i) for i in ordered[:top]],
    }


def gates_position(x, r, q, token):
    """Gates 1 to 4 of one position for the logits x against R32's r. `token` is the id the
    side under test takes as its largest. Returns the figures and four booleans."""
    x64 = x.astype(np.float64)
    r64 = r.astype(np.float64)
    head = np.array(q["head"], dtype=np.int64)
    mean = mean_abs(x, r)
    worst = float(np.max(np.abs(x64[head] - r64[head])))
    g1 = mean <= 2.0 * q["e_mean"]
    g2 = worst <= 2.0 * q["d"]
    g3 = token in q["candidates"]
    g4 = all(int(np.count_nonzero(x64 > x64[i])) < 10 for i in q["must10"])
    return {"mean": mean, "worst": worst, "g1": g1, "g2": g2, "g3": g3, "g4": g4}


def lowest_argmax(x):
    return int(np.argmax(x.astype(np.float64)))


def our_token(x, row, fed):
    """The id ours takes as its largest at this row (see READINGS)."""
    if row < FED:
        t = fed[row]
        if not float(x[t]) == float(np.max(x)):
            raise Refused(
                "ours fed an id that does not attain its row's maximum (row=%d id=%d)" % (row, t)
            )
        return t
    return lowest_argmax(x)


# ---------------------------------------------------------------- text files


def parse_blocks(path, first_line):
    """Header fields and per-case fields of one of the text files above."""
    lines = read_text(path).splitlines()
    if not lines or lines[0] != first_line:
        raise Refused("%s does not start with %r" % (path, first_line))
    head, cases, extra, cur = {}, {}, [], None
    for line in lines[1:]:
        if not line:
            continue
        key, _, rest = line.partition(" ")
        if key == "case":
            if cur is not None or rest in cases:
                raise Refused("%s: case %s is nested or repeated" % (path, rest))
            cur = rest
            cases[cur] = {"pos": []}
        elif key == "end":
            if cur is None:
                raise Refused("%s: end without case" % path)
            cur = None
        elif cur is not None:
            if key == "pos":
                cases[cur]["pos"].append(rest)
            elif key in cases[cur]:
                raise Refused("%s: case %s repeats %s" % (path, cur, key))
            else:
                cases[cur][key] = rest
        elif key in ("joint", "arm"):
            extra.append(line)
        elif key in head:
            raise Refused("%s repeats %s" % (path, key))
        else:
            head[key] = rest
    if cur is not None:
        raise Refused("%s: case %s has no end" % (path, cur))
    return head, cases, extra


def ints(text):
    return [int(t) for t in text.split()]


def read_cases(path):
    head, cases, _ = parse_blocks(path, "PR-MLX-2 cases")
    if tuple(cases) != CASES:
        raise Refused("the case file does not hold the nine cases in order (got=%s)" % list(cases))
    if head.get("source_ids_sha256") != IDS_SHA256:
        raise Refused("the case file was not cut from the named token id file")
    out = {}
    for name in CASES:
        v = ints(cases[name]["ids"])
        if v[0] != len(v) - 1 or v[0] == 0:
            raise Refused("case %s: the id count is wrong" % name)
        out[name] = v[1:]
    for name, (a, b) in NEW.items():
        if len(out[name]) != b - a:
            raise Refused("case %s has %d ids, expected %d" % (name, len(out[name]), b - a))
    return out


def write_cases(reference_txt, ids_u32, out_path):
    if sha256_file(ids_u32) != IDS_SHA256:
        raise Refused("the token id file is not the one named (sha256=%s)" % sha256_file(ids_u32))
    lines = read_text(reference_txt).splitlines()
    old = {}
    cur = None
    for line in lines:
        if line.startswith("case "):
            cur = line[5:]
        elif line.startswith("ids ") and cur is not None:
            old[cur] = line
            cur = None
    all_ids = np.fromfile(ids_u32, dtype="<u4")
    out = [
        "PR-MLX-2 cases",
        "source_reference_sha256 " + sha256_file(reference_txt),
        "source_ids_sha256 " + IDS_SHA256,
    ]
    for name in CASES:
        out.append("case " + name)
        if name in NEW:
            a, b = NEW[name]
            if b > all_ids.size:
                raise Refused("the token id file is too short for %s" % name)
            out.append("ids %d %s" % (b - a, " ".join(str(int(t)) for t in all_ids[a:b])))
        else:
            if name not in old:
                raise Refused("the PR-MLX-1 reference holds no case %s" % name)
            out.append(old[name])
        out.append("end")
    write_text(out_path, "\n".join(out) + "\n")


def read_ours(directory, label, cases_sha, vocab_expected=None):
    path = "%s/%s-ours.txt" % (directory, label)
    head, cases, extra = parse_blocks(path, "PR-MLX-2 ours")
    for key in ("checkpoint_label", "weights_digest", "setting", "commit", "cases_sha256", "vocab"):
        if key not in head:
            raise Refused("%s states no %s" % (path, key))
    if head["checkpoint_label"] != label:
        raise Refused("%s is for another checkpoint (%s)" % (path, head["checkpoint_label"]))
    if head["cases_sha256"] != cases_sha:
        raise Refused("%s was run on another case file" % path)
    if tuple(cases) != CASES:
        raise Refused("%s does not hold the nine cases in order" % path)
    vocab = int(head["vocab"])
    if vocab_expected is not None and vocab != vocab_expected:
        raise Refused("%s states vocab %d, the reference %d" % (path, vocab, vocab_expected))
    fed, shas = {}, {}
    for name in CASES:
        fed[name] = ints(cases[name]["fed32"])
        if len(fed[name]) != FED or any(t < 0 or t >= vocab for t in fed[name]):
            raise Refused("%s: case %s does not hold 32 ids of the vocabulary" % (path, name))
        shas[name] = cases[name]["OURS_sha256"]
        got = sha256_file("%s/%s-%s.OURS.f32" % (directory, label, name))
        if got != shas[name]:
            raise Refused("%s: the logits of %s are not the ones the run recorded" % (path, name))
    joint = {}
    for line in extra:
        parts = line.split()
        if len(parts) == 4 and parts[0] == "joint" and parts[2] == "JOINT_sha256":
            joint[parts[1]] = parts[3]
    return {"head": head, "fed": fed, "sha": shas, "joint": joint, "vocab": vocab, "path": path}


def format_ref_pos(row, q, arms):
    text = (
        "pos %d e_mean %.17g d %.17g m %.17g top1 %d top2 %d gap %.17g decided %s "
        "candidates %s must10 %s"
        % (
            row, q["e_mean"], q["d"], q["m"], q["top1"], q["top2"], q["gap"],
            "yes" if q["decided"] else "no",
            ",".join(map(str, q["candidates"])),
            ",".join(map(str, q["must10"])) or "none",
        )
    )
    for name, token, g in arms:
        text += " %s token %d mean %.17g worst %.17g gates %s" % (
            name, token, g["mean"], g["worst"],
            "".join("1" if g[k] else "0" for k in ("g1", "g2", "g3", "g4")),
        )
    return text


def parse_ref_pos(text):
    t = text.split()
    f = {t[i]: t[i + 1] for i in range(1, 19, 2)}
    return {
        "row": int(t[0]), "e_mean": float(f["e_mean"]), "d": float(f["d"]), "m": float(f["m"]),
        "top1": int(f["top1"]), "top2": int(f["top2"]), "gap": float(f["gap"]),
        "decided": f["decided"] == "yes", "candidates": ints(f["candidates"].replace(",", " ")),
        "must10": [] if f["must10"] == "none" else ints(f["must10"].replace(",", " ")),
    }


# ---------------------------------------------------------------- judge


def judge(cases_path, ref_txt, ref_dir, dir_a, dir_b, label, out_path):
    cases = read_cases(cases_path)
    cases_sha = sha256_file(cases_path)
    rhead, rcases, _ = parse_blocks(ref_txt, "PR-MLX-2 reference")
    if rhead.get("checkpoint_label") != label:
        raise Refused("the reference is for another checkpoint")
    if rhead.get("cases_sha256") != cases_sha:
        raise Refused("the reference was computed on another case file")
    if tuple(rcases) != CASES:
        raise Refused("the reference does not hold the nine cases in order")
    if rhead.get("R32_output_dtype") != R32_DTYPE:
        raise Refused(
            "the reference's float32 pass did not return float32 (R32_output_dtype=%s)"
            % rhead.get("R32_output_dtype")
        )
    vocab = int(rhead["vocab"])
    a = read_ours(dir_a, label, cases_sha, vocab)
    b = read_ours(dir_b, label, cases_sha, vocab)
    if rhead.get("ours_sha256") != sha256_file(a["path"]):
        raise Refused("the reference was not computed on the ids of run A")
    for key in ("weights_digest", "setting", "commit"):
        if a["head"][key] != b["head"][key]:
            raise Refused("runs A and B differ in %s" % key)

    out = [
        "PR-MLX-2 judgement",
        "checkpoint_label " + label,
        "weights_digest " + a["head"]["weights_digest"],
        "setting " + a["head"]["setting"],
        "commit " + a["head"]["commit"],
        "judge_sha256 " + sha256_file(__file__),
        "cases_sha256 " + cases_sha,
        "reference_sha256 " + sha256_file(ref_txt),
        "ours_A_sha256 " + sha256_file(a["path"]),
        "ours_B_sha256 " + sha256_file(b["path"]),
    ]
    fails = {k: 0 for k in ("g1", "g2", "g3", "g4")}
    total = decided = 0
    for name in CASES:
        if ints(rcases[name]["fed32"]) != a["fed"][name]:
            raise Refused("case %s: the reference fed other ids than ours chose" % name)
        r_path = "%s/%s-%s.R32.f32" % (ref_dir, label, name)
        if sha256_file(r_path) != rcases[name]["R32_sha256"]:
            raise Refused("case %s: the float32 logits are not the ones the reference recorded" % name)
        r = load_rows(r_path, vocab)
        half = {}
        for arm in ("S", "O"):
            h_path = "%s/%s-%s.%s.f32" % (ref_dir, label, name, arm)
            if sha256_file(h_path) != rcases[name].get(arm + "_sha256"):
                raise Refused(
                    "case %s: the half-precision logits (%s) are not the ones the reference recorded"
                    % (name, arm)
                )
            half[arm] = load_rows(h_path, vocab)
        x = load_rows("%s/%s-%s.OURS.f32" % (dir_a, label, name), vocab)
        if not np.isfinite(x).all():
            raise Refused("case %s: a logit of ours is not finite" % name)
        if len(rcases[name]["pos"]) != ROWS:
            raise Refused("case %s: the reference holds %d positions" % (name, len(rcases[name]["pos"])))
        out.append("case " + name)
        for row in range(ROWS):
            q = parse_ref_pos(rcases[name]["pos"][row])
            if q["row"] != row:
                raise Refused("case %s: positions out of order" % name)
            bounds = ref_position(r[row], half["S"][row], half["O"][row])
            for key in ("e_mean", "d"):
                if q[key] != bounds[key]:
                    raise Refused(
                        "case %s row %d: the reference text states another %s than its logits give "
                        "(text=%.17g, logits=%.17g)" % (name, row, key, q[key], bounds[key])
                    )
            again = decide(r[row], q["m"])
            for key in ("top1", "top2", "gap", "decided", "candidates", "must10"):
                if q[key] != again[key]:
                    raise Refused(
                        "case %s row %d: the reference text does not match its logits (%s)"
                        % (name, row, key)
                    )
            if q["m"] != 4.0 * q["d"]:
                raise Refused("case %s row %d: the margin is not four times d" % (name, row))
            q["head"] = again["head"]
            token = our_token(x[row], row, a["fed"][name])
            g = gates_position(x[row], r[row], q, token)
            total += 1
            decided += 1 if q["decided"] else 0
            for k in fails:
                fails[k] += 0 if g[k] else 1
            out.append(
                "pos %d decided %s token %d mean %.17g bound %.17g worst %.17g bound %.17g "
                "g1 %s g2 %s g3 %s g4 %s"
                % (
                    row, "yes" if q["decided"] else "no", token, g["mean"], 2.0 * q["e_mean"],
                    g["worst"], 2.0 * q["d"],
                    *("ok" if g[k] else "FAIL" for k in ("g1", "g2", "g3", "g4")),
                )
            )
        out.append("end")

    same = all(
        a["fed"][n] == b["fed"][n] and a["sha"][n] == b["sha"][n] for n in CASES
    )
    g6 = 2 * decided >= total
    joint_same = True
    for run, directory in ((a, dir_a), (b, dir_b)):
        for name in JOINT:
            if name not in run["joint"]:
                raise Refused("%s records no joint run of %s" % (run["path"], name))
            j_path = "%s/%s-%s.JOINT.f32" % (directory, label, name)
            if sha256_file(j_path) != run["joint"][name]:
                raise Refused("the joint logits of %s are not the ones the run recorded" % name)
            if run["joint"][name] != run["sha"][name]:
                joint_same = False
    gates = [
        ("1 mean error", fails["g1"] == 0, "%d of %d positions fail" % (fails["g1"], total)),
        ("2 error where it matters", fails["g2"] == 0, "%d of %d positions fail" % (fails["g2"], total)),
        ("3 the token", fails["g3"] == 0, "%d of %d positions fail" % (fails["g3"], total)),
        ("4 the top ten", fails["g4"] == 0, "%d of %d positions fail" % (fails["g4"], total)),
        ("5 same twice", same, "logits and ids of A and B %s" % ("equal" if same else "DIFFER")),
        ("6 not empty", g6, "%d of %d positions decided" % (decided, total)),
    ]
    for title, ok, detail in gates:
        out.append("gate %s: %s (%s)" % (title, "PASS" if ok else "FAIL", detail))
    out.append(
        "gate 7 two sequences in one plan: %s (decides server width only)"
        % ("bit-identical to solo" if joint_same else "DIFFERS from solo")
    )
    passed = all(ok for _, ok, _ in gates)
    out.append("server_width %s" % ("2 or more" if joint_same else "1"))
    out.append("checkpoint_result %s" % ("PASS" if passed else "FAIL"))
    write_text(out_path, "\n".join(out) + "\n")
    return passed


def verdict(paths):
    rows = []
    for p in paths:
        lines = read_text(p).splitlines()
        if not lines or lines[0] != "PR-MLX-2 judgement":
            raise Refused("%s is not a judgement" % p)
        f = dict(l.partition(" ")[::2] for l in lines if " " in l and not l.startswith(("pos", "gate")))
        rows.append((p, f))
    labels = {f["checkpoint_label"] for _, f in rows}
    if labels != {"8bit", "4bit"} or len(paths) != 2:
        raise Refused("a verdict needs the judgements of 8bit and 4bit, one each (got=%s)" % sorted(labels))
    for p, f in rows:
        if f.get("weights_digest") != WEIGHTS_DIGEST[f["checkpoint_label"]]:
            raise Refused(
                "%s: the %s judgement is of weights digest %s, not that checkpoint's (%s)"
                % (p, f["checkpoint_label"], f.get("weights_digest"), WEIGHTS_DIGEST[f["checkpoint_label"]])
            )
    for p, f in rows:
        if "judge_sha256" not in f:
            raise Refused("%s states no judge_sha256" % p)
    if len({f["judge_sha256"] for _, f in rows}) != 1:
        raise Refused("the two judgements were made by different versions of the judge (judge_sha256 differs)")
    if len({(f["setting"], f["commit"], f["cases_sha256"]) for _, f in rows}) != 1:
        raise Refused("the two judgements are of different settings, commits or case files")
    ok = True
    for _, f in rows:
        ok = ok and f.get("checkpoint_result") == "PASS"
        print(
            "%s %s %s weights %s"
            % (f["checkpoint_label"], f["setting"], f.get("checkpoint_result"), f["weights_digest"])
        )
    print("judge_sha256 %s" % rows[0][1]["judge_sha256"])
    print("PR-MLX-2 %s" % ("PASS" if ok else "FAIL"))
    return ok


def main(argv):
    try:
        if len(argv) == 5 and argv[1] == "cases":
            write_cases(argv[2], argv[3], argv[4])
            return 0
        if len(argv) == 9 and argv[1] == "judge":
            return 0 if judge(*argv[2:9]) else 1
        if len(argv) >= 3 and argv[1] == "verdict":
            return 0 if verdict(argv[2:]) else 1
    except Refused as e:
        print("pr_mlx2: refused: %s" % e, file=sys.stderr)
        return 2
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
