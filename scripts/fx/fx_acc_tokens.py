"""PR-FX-ACC-1 part B (ONE_MIND.md section 3.4.5.5): the fixed-point run's 33 tokens of each PR-MLX-3 case against
mlx-lm's float32 pass over the same case and the same ids, under PR-MLX-3's own near-tie rule (gate 3).

Python is the check only. Nothing here is inside the model boundary.

  python -I -B fx_acc_tokens.py ours  <fixed file> <label> <out dir>
      Writes <out dir>/<label>-ours.txt in the layout reference.py's mode mlx3 reads: the 32 ids the fixed run fed
      per case (its first 32 tokens), and no logits (the fixed step refuses to return logits). reference.py mlx3 then
      writes <label>-reference3.txt: per case and row j (0..32), R32's top ids and the candidates of the near-tie
      rule, m = 4 d, d taken from mlx-lm's two bf16 computations (pr_mlx2.py decide, pr_mlx3_judge.py position).

  python -I -B fx_acc_tokens.py judge <fixed file> <label>-reference3.txt <label> <out report>
      Row j's token of ours is the fixed run's (j+1)-th token: the id it chose there. Gate 3 holds at a row when that
      id is among the row's candidates. The report gives, per case, the rows where ours is not R32's largest id
      (with their decided flag and R32 gap) and the rows where gate 3 fails; the verdict is PASS when gate 3 holds
      at all 429 rows. Exit status 0 pass, 1 fail, 2 refused.

The ours text is rebuilt from the fixed file and its sha256 must be the one the reference states (ours_sha256), so
a reference made from other ids is refused.

Provenance: written in this repository (2026-12-23, PR-FX-ACC-1, ONE_MIND.md 3.4.5.5). No source counterpart.
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.normpath(os.path.join(HERE, "..", ".."))
CASES = ("chat-b02", "chat-b04", "p1-64", "p1-256", "p1-1024", "one", "new-a", "new-b", "new-c",
         "held-a", "held-b", "held-c", "held-d")
CASES_SHA256 = "ca8c13dfc811e56450ef5043e36aaaf6daceb88e76204c7a62a786d7b9ceb864"
FED = 32


class Refused(Exception):
    pass


def read_fixed(path):
    lines = open(path, encoding="utf-8").read().splitlines()
    if not lines or lines[0] != "parity fixed":
        raise Refused("%s is not a `parity fixed` file" % path)
    head, toks, cur = {}, {}, None
    for line in lines[1:]:
        key, _, val = line.partition(" ")
        if key == "case":
            cur = val
        elif key == "tokens" and cur is not None:
            toks[cur] = [int(x) for x in val.split()]
        elif cur is None:
            head[key] = val
    if head.get("cases_sha256") != CASES_SHA256:
        raise Refused("%s was not run on the PR-MLX-3 case file" % path)
    if tuple(toks) != CASES:
        raise Refused("%s does not hold the thirteen cases in order" % path)
    for name, t in toks.items():
        if len(t) != FED + 1:
            raise Refused("%s: case %s holds %d tokens, not 33" % (path, name, len(t)))
    return head, toks


def ours_text(fixed_path, label):
    head, toks = read_fixed(fixed_path)
    lines = ["PR-MLX-3 ours", "checkpoint_label " + label, "weights_digest " + head["weights_digest"],
             "setting fixed-ids-only (parity fixed; no logits)", "commit " + head["commit"],
             "cases_sha256 " + CASES_SHA256, "fixed_sha256 " + hashlib.sha256(open(fixed_path, "rb").read()).hexdigest()]
    for name in CASES:
        lines += ["case " + name, "fed32 " + " ".join(map(str, toks[name][:FED])), "end"]
    return "\n".join(lines) + "\n", toks


def read_reference(path):
    lines = open(path, encoding="utf-8").read().splitlines()
    if not lines or lines[0] != "PR-MLX-3 reference":
        raise Refused("%s is not a PR-MLX-3 reference" % path)
    head, rows, cur = {}, {}, None
    for line in lines[1:]:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "case":
            cur = parts[1]
            rows[cur] = {}
        elif parts[0] == "pos" and cur is not None:
            f = dict(zip(parts[2::2], parts[3::2]))
            rows[cur][int(parts[1])] = {
                "top1": int(f["top1"]), "top2": int(f["top2"]), "gap": float(f["gap"]), "m": float(f["m"]),
                "decided": f["decided"] == "yes", "candidates": [int(x) for x in f["candidates"].split(",")]}
        elif cur is None and len(parts) >= 2:
            head[parts[0]] = parts[1]
    return head, rows


def judge(fixed_path, ref_path, label, out_path):
    text, toks = ours_text(fixed_path, label)
    head, rows = read_reference(ref_path)
    if head.get("checkpoint_label") != label:
        raise Refused("%s is for another checkpoint" % ref_path)
    if head.get("ours_sha256") != hashlib.sha256(text.encode()).hexdigest():
        raise Refused("%s was made from other ids than %s" % (ref_path, fixed_path))
    out = ["PR-FX-ACC-1 part B", "checkpoint_label " + label, "fixed_sha256 " + hashlib.sha256(
        open(fixed_path, "rb").read()).hexdigest(), "reference_sha256 " + hashlib.sha256(
        open(ref_path, "rb").read()).hexdigest(), "rule PR-MLX-3 gate 3: ours' id among R32's candidates, m = 4 d"]
    total = fails = not_top = decided_not_top = 0
    for name in CASES:
        if sorted(rows.get(name, {})) != list(range(FED + 1)):
            raise Refused("%s: case %s does not hold rows 0 to 32" % (ref_path, name))
        notes = []
        for j in range(FED + 1):
            q, t = rows[name][j], toks[name][j]
            total += 1
            ok = t in q["candidates"]
            fails += not ok
            if t != q["top1"]:
                not_top += 1
                decided_not_top += q["decided"]
                notes.append("row %d ours %d R32 top1 %d gap %.6g m %.6g decided %s gate3 %s" % (
                    j, t, q["top1"], q["gap"], q["m"], "yes" if q["decided"] else "no", "PASS" if ok else "FAIL"))
        out.append("case %s rows 33 not_R32_top1 %d gate3_fail %d" % (name, len(notes), sum("FAIL" in n for n in notes)))
        out += ["  " + n for n in notes]
    out.append("rows %d ours_not_R32_top1 %d of_them_decided %d gate3_fail %d" % (total, not_top, decided_not_top, fails))
    out.append("verdict %s" % ("PASS" if fails == 0 else "FAIL"))
    open(out_path, "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    return 0 if fails == 0 else 1


def main(argv):
    try:
        if len(argv) == 5 and argv[1] == "ours":
            text, _ = ours_text(argv[2], argv[3])
            os.makedirs(argv[4], exist_ok=True)
            open(os.path.join(argv[4], "%s-ours.txt" % argv[3]), "w").write(text)
            return 0
        if len(argv) == 6 and argv[1] == "judge":
            return judge(argv[2], argv[3], argv[4], argv[5])
        print(__doc__, file=sys.stderr)
        return 2
    except Refused as e:
        print("REFUSED: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
