#!/usr/bin/env bash
# Packet B-7. Provenance: ONE_MIND.md §8.4.7 and §9.
# Caller pattern: scripts/bench (packet B-1): read committed raw files and
# do not re-measure. Consumer: the CI step "Reproduction kit (rows that need
# no M1)" in .github/workflows/gate.yml.
#
# Re-derives every MEASURED row of §9 whose figure is a hash, a count, or a
# committed file, using python3 (standard library) or the reader the row
# names. A row whose tier is T-M1, or whose reproduce command needs Apple
# tools, mlx, omlx, a checkpoint under ~/models, or evidence §9 says is no
# longer in the tree, is listed as `M1 <row> <command>` and is not a failure.
# A named evidence path that is absent is `NOT RUN`, not a hash mismatch.
# A present file whose hash disagrees with the row or with a SHA256SUMS or
# MANIFEST beside it fails the kit. Nothing is downloaded.
#
# Usage: all.sh [--root DIR] [--verdicts]
#   --root DIR   prefer this tree for a relative path when the file exists
#                there, otherwise the repository. scripts/repro/test_all.sh
#                uses it so a planted bad hash is not written into evidence.
#   --verdicts   a verdict that is not read because its reader finds no numpy
#                (requirements.txt here) fails the kit. The CI step asks for it.

set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
root=""
verdicts=""

usage() {
    sed -n '3,22p' "$0"
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --root)
            root="${2:-}"
            if [ -z "$root" ]; then
                echo "all.sh: --root needs a directory" >&2
                exit 2
            fi
            shift 2
            ;;
        --verdicts)
            verdicts=1
            shift
            ;;
        *)
            echo "all.sh: unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

export ATOMA_REPO="$repo"
export ATOMA_ROOT="$root"
export ATOMA_VERDICTS="$verdicts"

python3 - << 'PY'
import hashlib
import math
import os
import re
import subprocess
import tempfile
import shutil
import sys
from pathlib import Path

REPO = Path(os.environ["ATOMA_REPO"])
_root = os.environ.get("ATOMA_ROOT") or ""
ROOT = Path(_root) if _root else None

ELLIPSIS = re.compile(r"([0-9a-f]{4,})(?:…|\.\.\.)([0-9a-f]{4,})")
FULL_HEX = re.compile(r"\b([0-9a-f]{64})\b")


def resolve(rel):
    rel = str(rel).lstrip("./")
    if ROOT is not None:
        cand = ROOT / rel
        if cand.exists():
            return cand
    return REPO / rel


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def line_count(path):
    data = path.read_bytes()
    n = data.count(b"\n")
    if data and not data.endswith(b"\n"):
        n += 1
    return n


def ellipsis_matches(digest, token):
    if "…" in token:
        pre, suf = token.split("…", 1)
    elif "..." in token:
        pre, suf = token.split("...", 1)
    else:
        return digest == token
    return digest.startswith(pre) and digest.endswith(suf)


def parse_sums(text):
    rows = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([0-9a-fA-F]{64})\s+\*?(.+)$", line)
        if not m:
            return None, "unreadable sums line: %s" % raw
        rows.append((m.group(1).lower(), m.group(2).strip()))
    return rows, None


def check_sums(sums_rel):
    """Hash every listed file that exists. Absence is not a mismatch."""
    path = resolve(sums_rel)
    if not path.is_file():
        return None  # sums file itself absent
    rows, err = parse_sums(path.read_text())
    if err:
        return {"fail": err, "ok": 0, "missing": 0}
    base = str(Path(sums_rel).parent)
    ok = 0
    missing = 0
    fails = []
    for digest, name in rows:
        listed = name[2:] if name.startswith("./") else name
        rel = str(Path(base) / listed)
        fp = resolve(rel)
        if not fp.is_file():
            missing += 1
            continue
        got = sha256_file(fp)
        if got != digest:
            fails.append("%s hash mismatch (recorded %s… got %s…)" % (rel, digest[:12], got[:12]))
        else:
            ok += 1
    return {"fail": "; ".join(fails), "ok": ok, "missing": missing}


MLX3_HELD = ("held-a", "held-b", "held-c", "held-d")
MLX3_BOUNDS = {"8bit": (0.415857, 0.029673), "4bit": (0.358169, 0.028471)}  # calibration/summary.txt, 6 places


def mlx3_stated(path, kinds):
    """{(case, kind): sha256} stated in an ours or reference text of PR-MLX-3."""
    out, case = {}, None
    for line in path.read_text().splitlines():
        t = line.split()
        if len(t) == 2 and t[0] == "case":
            case = t[1]
        elif len(t) == 2 and t[0] == "end":
            case = None
        elif len(t) == 2 and case and t[0][:-7] in kinds and t[0].endswith("_sha256"):
            out[(case, t[0][:-7])] = t[1]
        elif len(t) == 4 and t[0] == "joint" and t[2] == "JOINT_sha256" and "JOINT" in kinds:
            out[(t[1], "JOINT")] = t[3]
    return out


def recheck_mlx3_run(base, settings=("gather-sdpa", "paged-decode")):
    """R-030 certifier check (review pr-mlx-3-run-R15): the verdict reader reads only the judge's result
    words, so re-derive from the committed numbers what can be re-derived without the logits, and bind
    every committed text file to the judgement and to SHA256SUMS. Returns a reason or None."""
    sums_rows, err = parse_sums(resolve(base + "/SHA256SUMS").read_text())
    if err:
        return err
    sums = {name[2:] if name.startswith("./") else name: d for d, name in sums_rows}
    for setting in settings:
        for label in ("8bit", "4bit"):
            pre = "%s/%s/%s" % (base, setting, label)
            texts = {k: resolve("%s-%s.txt" % (pre, k)) for k in ("judgement", "reference3", "ours-A", "ours-B")}
            if not all(f.is_file() for f in texts.values()):
                return "%s %s: a committed text is absent" % (setting, label)
            head, lines = {}, texts["judgement"].read_text().splitlines()
            for line in lines:
                k, _, v = line.partition(" ")
                if not line.startswith(("pos ", "gate ", "case ", "part_result ")):
                    head.setdefault(k, v)
            if head.get("checkpoint_label") != label or head.get("setting") != setting:
                return "%s %s: the judgement names another checkpoint or setting" % (setting, label)
            for key, name in (("reference_sha256", "reference3"), ("ours_A_sha256", "ours-A"), ("ours_B_sha256", "ours-B")):
                if head.get(key) != sha256_file(texts[name]):
                    return "%s %s: %s is not the committed %s text" % (setting, label, key, name)
            # every logits hash a text states is the one SHA256SUMS lists, and nothing else is listed
            stated = {}
            for run, text, kinds in (("A", "ours-A", ("OURS", "JOINT")), ("B", "ours-B", ("OURS", "JOINT")),
                                     ("ref", "reference3", ("R32", "S", "O"))):
                for (case, kind), d in mlx3_stated(texts[text], kinds).items():
                    stated["%s/%s/%s/%s-%s.%s.f32" % (setting, label, run, label, case, kind)] = d
            listed = {k: v for k, v in sums.items() if k.startswith("%s/%s/" % (setting, label))}
            if stated != listed:
                return "%s %s: the texts and SHA256SUMS state different logits (%d stated, %d listed)" % (
                    setting, label, len(stated), len(listed))
            b_max, b_avg = (float(head.get("B_max", "nan")), float(head.get("B_avg", "nan")))
            want = MLX3_BOUNDS[label]
            if round(b_max, 6) != want[0] or round(b_avg, 6) != want[1]:
                return "%s %s: the judgement states other offset bounds than the frozen ones" % (setting, label)
            parts, case = {"old": [], "held-out": []}, None
            for line in lines:
                t = line.split()
                if t[:1] == ["case"]:
                    case = t[1]
                if t[:1] != ["pos"]:
                    continue
                if len(t) != 26 or t[2] != "decided" or t[6] != "shape" or t[12] != "worst":
                    return "%s %s: unreadable position line: %s" % (setting, label, line[:60])
                shape, b1, off, worst, b2 = (float(t[i]) for i in (7, 9, 11, 13, 15))
                said = dict(zip(t[16::2], t[17::2]))
                derived = {"1a": shape <= b1, "1b": abs(off) <= b_max, "2": worst <= b2}
                for g, ok in derived.items():
                    if said.get(g) != ("ok" if ok else "FAIL"):
                        return "%s %s %s pos %s: gate %s says %s, its numbers say %s" % (
                            setting, label, case, t[1], g, said.get(g), "ok" if ok else "FAIL")
                parts["held-out" if case in MLX3_HELD else "old"].append((t[3] == "yes", said, abs(off)))
            if [len(parts["old"]), len(parts["held-out"])] != [297, 132]:
                return "%s %s: the judgement holds %d and %d positions, want 297 and 132" % (
                    setting, label, len(parts["old"]), len(parts["held-out"]))
            gate, detail = {}, {}
            for line in lines:
                m = re.match(r"^gate (\d\w?) (.+?), (old|held-out): (PASS|FAIL) \((.*)\)$", line)
                if m:
                    gate[(m.group(3), m.group(1), m.group(2))] = m.group(4) == "PASS"
                    detail[(m.group(3), m.group(1), m.group(2))] = m.group(5)
            same = head.get("ours_A_sha256") == head.get("ours_B_sha256")
            all_pass = True
            for part, rows in parts.items():
                n = len(rows)
                derived = {
                    ("1a", "shape error"): all(s.get("1a") == "ok" for _, s, _ in rows),
                    ("1b", "offset at every position"): all(s.get("1b") == "ok" for _, s, _ in rows),
                    ("1b", "offset on average"): math.fsum(o for _, _, o in rows) / n <= b_avg,
                    ("2", "error where it matters"): all(s.get("2") == "ok" for _, s, _ in rows),
                    ("3", "the token"): all(s.get("3") == "ok" for _, s, _ in rows),
                    ("4", "the top ten"): all(s.get("4") == "ok" for _, s, _ in rows),
                    ("5", "same twice"): same,
                    ("6", "not empty"): 2 * sum(d for d, _, _ in rows) >= n,
                }
                said_detail = {
                    ("1b", "offset on average"): "mean %.17g bound %.17g" % (math.fsum(o for _, _, o in rows) / n, b_avg),
                    ("5", "same twice"): "logits and ids of A and B %s" % ("equal" if same else "DIFFER"),
                    ("6", "not empty"): "%d of %d positions decided" % (sum(d for d, _, _ in rows), n),
                }
                for g, title in (("1a", "shape error"), ("1b", "offset at every position"), ("2", "error where it matters"),
                                 ("3", "the token"), ("4", "the top ten")):
                    said_detail[(g, title)] = "%d of %d positions fail" % (sum(s.get(g) != "ok" for _, s, _ in rows), n)
                for key, text in said_detail.items():
                    if detail.get((part,) + key) != text:
                        return "%s %s: gate %s %s, %s states other figures than its positions give" % (
                            setting, label, key[0], key[1], part)
                for (g, title), ok in derived.items():
                    if gate.get((part, g, title)) != ok:
                        return "%s %s: gate %s %s, %s does not follow from its positions" % (setting, label, g, title, part)
                good = all(derived.values())
                if ("part_result %s %s" % (part, "PASS" if good else "FAIL")) not in lines:
                    return "%s %s: part_result %s does not follow from its gates" % (setting, label, part)
                all_pass = all_pass and good
            if ("checkpoint_result %s" % ("PASS" if all_pass else "FAIL")) not in lines:
                return "%s %s: checkpoint_result does not follow from its parts" % (setting, label)
    return None


def load_ledger():
    text = (REPO / "ONE_MIND.md").read_text()
    start = text.index("## 9. Results ledger")
    end = text.index("### 9.1")
    rows = []
    for line in text[start:end].splitlines():
        if not re.match(r"\| R-\d{3} ", line):
            continue
        cells = [p.strip() for p in line.split("|")][1:-1]
        if len(cells) != 8:
            raise SystemExit("all.sh: %s has %d table cells, want 8" % (line[:12], len(cells)))
        rows.append({
            "id": cells[0],
            "claim": cells[2],
            "label": cells[3],
            "tier": cells[4],
            "evidence": cells[6],
            "reproduce": cells[7],
        })
    return rows


def command_of(cell):
    return re.sub(r"\s+", " ", cell.replace("`", "")).strip()


def needs_m1(row):
    if "T-M1" in row["tier"]:
        return True
    blob = row["claim"] + "\n" + row["evidence"]
    if "no longer in the tree" in blob:
        return True
    cmd = row["reproduce"]
    low = cmd.lower()
    if re.search(r"mlx|omlx", low):
        return True
    if re.search(r"clang|homebrew|xcode|\bmetal\b", low):
        return True
    if "stream.c" in cmd:
        return True
    if re.search(r"~/models|/models/|models/Qwen", cmd):
        return True
    return False


def blob(row):
    return row["claim"] + "\n" + row["evidence"]


def require_ellipsis(digest, text, label):
    tokens = ELLIPSIS.findall(text)
    if not tokens:
        return "%s: the row records no abbreviated hash" % label
    for pre, suf in tokens:
        token = pre + "…" + suf
        if ellipsis_matches(digest, token):
            return None
    return "%s %s…%s matches no hash the row records" % (label, digest[:8], digest[-5:])


def parity_dir(rel, text):
    """Trace hash, line count, and the eight suite names. None if the dir is absent."""
    base = resolve(rel)
    receipt = base / "RECEIPT.txt"
    source = base / "trace_source.txt"
    refactored = base / "trace_refactored.txt"
    suites = base / "suites.txt"
    if not receipt.is_file() or not source.is_file() or not refactored.is_file():
        return None, "evidence %s is absent" % rel
    fails = []
    rec = receipt.read_text()
    m = re.search(r"trace_sha256=([0-9a-f]{64})", rec)
    n = re.search(r"trace_lines=(\d+)", rec)
    if not m or not n:
        fails.append("RECEIPT.txt has no trace_sha256 or trace_lines")
        return fails, None
    recorded = m.group(1)
    for name, path in (("trace_source.txt", source), ("trace_refactored.txt", refactored)):
        got = sha256_file(path)
        if got != recorded:
            fails.append("%s sha256 %s… disagrees with RECEIPT %s…" % (name, got[:12], recorded[:12]))
        if line_count(path) != int(n.group(1)):
            fails.append("%s has %d lines, RECEIPT says %s" % (name, line_count(path), n.group(1)))
    if text:
        err = require_ellipsis(recorded, text, "trace")
        if err:
            fails.append(err)
    if suites.is_file():
        passed = [ln for ln in suites.read_text().splitlines() if ln.startswith("PASS ")]
        if len(passed) != 8 or len(suites.read_text().splitlines()) != 8:
            fails.append("suites.txt is not 8 PASS lines")
        if "P2: PASS 8/8" not in rec:
            fails.append("RECEIPT does not record P2 8/8")
    else:
        fails.append("suites.txt is absent")
    note = "trace sha256 %s…%s lines=%s suites=8" % (recorded[:8], recorded[-5:], n.group(1))
    return fails, note


def timeline_counts(rel):
    path = resolve(rel)
    if not path.is_file():
        return None, "evidence %s is absent" % rel
    text = path.read_text()
    steps = set(re.findall(r"steps=(\d+)", text))
    rounds = set(re.findall(r"round=(\d+)", text))
    fails = []
    if steps != {"199"}:
        fails.append("steps are %s, the row states 199" % sorted(steps))
    if rounds != {"1", "2", "3"}:
        fails.append("rounds are %s, the row states 3" % sorted(rounds))
    return fails, "steps=199 rounds=3"


def discover_trace(trace_rel, sums_rel, text):
    trace = resolve(trace_rel)
    sums = resolve(sums_rel)
    if not trace.is_file():
        return None, "evidence %s is absent" % trace_rel
    got = sha256_file(trace)
    fails = []
    if sums.is_file():
        recorded = sums.read_text().split()[0]
        if recorded != got:
            fails.append("%s records %s… but trace.txt is %s…" % (sums_rel, recorded[:12], got[:12]))
    else:
        fails.append("%s is absent" % sums_rel)
    err = require_ellipsis(got, text, "trace")
    # A full hash in the row (R-016) has no ellipsis to miss; accept either.
    full = FULL_HEX.findall(text)
    if err and got not in full:
        fails.append(err)
    lines = trace.read_text().splitlines()
    cases = sum(1 for ln in lines if ln.startswith("case "))
    same = sum(1 for ln in lines if ln.startswith("  verdict") and "SAME" in ln)
    declared = sum(1 for ln in lines if ln.startswith("  verdict") and "DECLARED" in ln)
    if (cases, same, declared) != (55, 33, 22):
        fails.append("trace cases=%d same=%d declared=%d, the row states 55, 33, 22" % (cases, same, declared))
    note = "trace sha256 %s…%s cases=55 same=33 declared=22" % (got[:8], got[-5:])
    return fails, note


def named_file_hashes(directory_rel, text):
    pairs = re.findall(
        r"`([A-Za-z0-9_.-]+\.(?:txt|json))`(?:\s+sha256)?\s+`([0-9a-f]+)(?:…|\.\.\.)([0-9a-f]+)`",
        text,
    )
    if len(pairs) < 6:
        return ["could not read the six file hashes the row records"], None
    fails = []
    checked = 0
    for name, pre, suf in pairs:
        fp = resolve(str(Path(directory_rel) / name))
        if not fp.is_file():
            continue  # absence is not a mismatch (m1.txt is named elsewhere)
        got = sha256_file(fp)
        if not (got.startswith(pre) and got.endswith(suf)):
            fails.append("%s sha256 %s…%s disagrees with %s…%s" % (name, got[:8], got[-4:], pre, suf))
        else:
            checked += 1
    if checked == 0 and not fails:
        return None, "no named hash file is present"
    return fails, "file hashes checked=%d" % checked


def entropy_from_tsv(tsv_path, bits):
    rows = []
    lines = tsv_path.read_text().splitlines()
    for ln in lines[1:]:
        parts = ln.split("\t")
        hist = [int(x) for x in parts[4:]]
        rows.append((int(parts[2]), hist))
    if not rows:
        return None
    n = sum(c for c, _ in rows)
    total = None
    for codes, hist in rows:
        if sum(hist) != codes:
            return None
        if total is None:
            total = hist[:]
        else:
            for i, c in enumerate(hist):
                total[i] += c
    if sum(total) != n:
        return None

    def entropy(hist):
        n_ = sum(hist)
        if n_ == 0:
            return None
        return -math.fsum((c / n_) * math.log2(c / n_) for c in hist if c)

    h_all = entropy(total)
    h_per = math.fsum(entropy(h) * c for c, h in rows) / n
    def bytes_of(h):
        return int(format(n * h / 8, ".0f"))
    return {
        "tensors": len(rows),
        "codes": n,
        "stored": n * bits // 8,
        "bits_all": h_all,
        "bits_per": h_per,
        "bytes_all": bytes_of(h_all),
        "bytes_per": bytes_of(h_per),
    }


def totals_field(text, key):
    m = re.search(r"^%s\s+([0-9.]+)\s+bits_per_code bytes\s+(\d+)" % key, text, re.M)
    if not m:
        return None
    return m.group(1), int(m.group(2))


def check_row(row):
    """Return (status, detail). status is ok, fail, absent, or none."""
    rid = row["id"]
    text = blob(row)
    fails = []

    if rid in ("R-001", "R-013"):
        got, note = parity_dir("evidence/intake/engine-core/parity/linux-x86_64", text if rid == "R-001" else "")
        if got is None and rid == "R-001":
            return "absent", note
        if rid == "R-001":
            fails.extend(got or [])
            detail = note
        else:
            # R-013 states the trace hash of R-001, which is this receipt.
            if got is None:
                return "absent", note
            fails.extend(got or [])
            t_fails, t_note = timeline_counts("evidence/intake/engine-core/timeline/linux-x86_64.txt")
            if t_fails is None:
                return "absent", t_note
            fails.extend(t_fails)
            detail = "%s; %s" % (note, t_note)
        return ("fail", "; ".join(fails)) if fails else ("ok", detail)

    if rid == "R-002":
        t_fails, t_note = timeline_counts("evidence/intake/engine-core/timeline/linux-x86_64.txt")
        if t_fails is None:
            return "absent", t_note
        if t_fails:
            return "fail", "; ".join(t_fails)
        # The file header is the R-013 sitting. The step and round counts are
        # the figures both rows state and the file still records. The earlier
        # microsecond ranges are not a separate raw file, so they are not
        # recomputed here.
        return "ok", t_note + " (microsecond ranges are the R-013 record in this file, not recomputed)"

    if rid == "R-005":
        got, note = parity_dir("evidence/intake/engine-core/parity/darwin-arm64", text)
        if got is None:
            return "absent", note
        if got:
            return "fail", "; ".join(got)
        return "ok", note

    if rid == "R-006":
        got, note = named_file_hashes("evidence/intel/m1", text)
        if got is None and note and note.startswith("no named"):
            return "absent", note
        if got:
            return "fail", "; ".join(got)
        return "ok", note

    if rid == "R-007":
        got, note = discover_trace(
            "evidence/intake/discover/parity/trace.txt",
            "evidence/intake/discover/parity/trace.sha256",
            text,
        )
        if got is None:
            return "absent", note
        if got:
            return "fail", "; ".join(got)
        return "ok", note

    if rid == "R-009":
        report = check_sums("evidence/baselines/m1/MANIFEST.sha256")
        if report is None:
            return "absent", "evidence/baselines/m1/MANIFEST.sha256 is absent"
        if report["fail"]:
            return "fail", report["fail"]
        if report["ok"] == 0:
            return "absent", "manifest files are absent"
        return "ok", "MANIFEST.sha256 %d files" % report["ok"]

    if rid == "R-011":
        sums = resolve("evidence/baselines/m1/amendment2/prompts.sha256")
        if not sums.is_file():
            return "absent", "prompts.sha256 is absent"
        recorded = []
        for line in sums.read_text().splitlines():
            if not line.strip():
                continue
            recorded.append(line.split()[0])
        tokens = ELLIPSIS.findall(text)
        matched = 0
        for pre, suf in tokens:
            if any(h.startswith(pre) and h.endswith(suf) for h in recorded):
                matched += 1
        if matched < 3:
            return "fail", "prompt hashes in prompts.sha256 disagree with the row (%d of 3)" % matched
        # The prompt files themselves are not in the tree. That is absence.
        return "ok", "prompt sha256 prefixes match prompts.sha256 (prompt files absent, not hashed)"

    if rid == "R-014":
        fetch = resolve("evidence/bandwidth/m1/fetch.txt")
        stdout = resolve("evidence/bandwidth/m1/stdout.txt")
        if not fetch.is_file() or not stdout.is_file():
            return "absent", "evidence/bandwidth/m1 raw files are absent"
        fetch_text = fetch.read_text()
        out = stdout.read_text()
        m = re.search(r"sha256 ([0-9a-f]{64})", fetch_text)
        if not m:
            return "fail", "fetch.txt records no sha256"
        err = require_ellipsis(m.group(1), text + "\n" + row["reproduce"], "stream.c")
        if err:
            fails.append(err)
        for piece in (
            "57296.8",
            "46762.5",
            "47371.0",
            "46233.1",
            "Solution Validates:",
            "(= 6177 clock ticks)",
            "Number of Threads counted = 8",
        ):
            if piece not in out:
                fails.append("stdout.txt does not contain %s" % piece)
        if fails:
            return "fail", "; ".join(fails)
        return "ok", "stream.c sha256 in fetch.txt; four rates and the validation lines in stdout.txt"

    if rid == "R-015":
        stdout = resolve("evidence/metal4/m1/stdout.txt")
        if not stdout.is_file():
            return "absent", "evidence/metal4/m1/stdout.txt is absent"
        if "supported=1" not in stdout.read_text():
            return "fail", "stdout.txt does not contain supported=1"
        return "ok", "supported=1"

    if rid == "R-016":
        got, note = discover_trace(
            "evidence/intake/discover/parity/darwin-arm64/trace.txt",
            "evidence/intake/discover/parity/darwin-arm64-trace.sha256",
            text,
        )
        if got is None:
            return "absent", note
        if got:
            return "fail", "; ".join(got)
        return "ok", note

    if rid == "R-017":
        hashes = FULL_HEX.findall(row["claim"])
        if len(hashes) < 2:
            return "fail", "the row does not state two weights digests"
        eight = resolve("evidence/weights/m1/8bit-stdout.txt")
        four = resolve("evidence/weights/m1/4bit-stdout.txt")
        if not eight.is_file() or not four.is_file():
            return "absent", "evidence/weights/m1 stdout is absent"
        if hashes[0] not in eight.read_text():
            fails.append("8bit-stdout.txt does not contain the row's 8-bit digest")
        if hashes[1] not in four.read_text():
            fails.append("4bit-stdout.txt does not contain the row's 4-bit digest")
        if fails:
            return "fail", "; ".join(fails)
        return "ok", "weights digests in the committed stdout"

    if rid in ("R-018",):
        got, note = parity_dir("evidence/intake/engine-core/parity/darwin-arm64", text)
        if got is None:
            return "absent", note
        if got:
            return "fail", "; ".join(got)
        return "ok", note

    if rid == "R-019":
        trace = resolve("evidence/intake/tokenizer/parity/darwin-arm64/trace.txt")
        receipt = resolve("evidence/intake/tokenizer/parity/darwin-arm64/receipt.txt")
        if not trace.is_file() or not receipt.is_file():
            return "absent", "tokenizer parity evidence is absent"
        got = sha256_file(trace)
        rec = receipt.read_text()
        m = re.search(r"trace sha256 \(first four groups\): ([0-9a-f]{64})", rec)
        if not m or m.group(1) != got:
            fails.append("trace.txt sha256 disagrees with the receipt")
        else:
            err = require_ellipsis(got, text, "trace")
            if err:
                fails.append(err)
        for label, key in (("vocabulary", "dbd5f7d7"), ("program", "d660b8ea")):
            mm = re.search(r"%s digest \([^)]+\): ([0-9a-f]{64})" % label, rec)
            if not mm:
                fails.append("receipt has no %s digest" % label)
            else:
                err = require_ellipsis(mm.group(1), text, label)
                if err:
                    fails.append(err)
        if "pieces=248044" not in rec or "merges=247587" not in rec or "added=33" not in rec:
            fails.append("receipt counts disagree with 248044 pieces, 247587 merges, 33 added")
        if fails:
            return "fail", "; ".join(fails)
        return "ok", "trace sha256 %s…%s" % (got[:8], got[-6:])

    if rid == "R-021":
        report = check_sums("evidence/m1/paged-sdpa/MANIFEST.sha256")
        if report is None:
            return "absent", "MANIFEST.sha256 is absent"
        if report["fail"]:
            fails.append(report["fail"])
        csv = resolve("evidence/m1/paged-sdpa/raw_samples.csv")
        summary = resolve("evidence/m1/paged-sdpa/summary.txt")
        if not csv.is_file() or not summary.is_file():
            if fails:
                return "fail", "; ".join(fails)
            return "absent", "raw_samples.csv or summary.txt is absent"
        proc = subprocess.run(
            [sys.executable, str(REPO / "scripts/bench/paged_sdpa_summary.py"), csv.name],
            cwd=str(csv.parent),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            fails.append("paged_sdpa_summary.py exit %d" % proc.returncode)
        elif proc.stdout != summary.read_text():
            fails.append("paged_sdpa_summary.py disagrees with summary.txt")
        if fails:
            return "fail", "; ".join(fails)
        return "ok", "MANIFEST.sha256 %d files; reader matches summary.txt" % report["ok"]

    if rid == "R-022":
        report = check_sums("evidence/m1/mlx2/run/SHA256SUMS")
        if report and report["fail"]:
            fails.append(report["fail"])
        pairs = (
            ("gather-sdpa", "evidence/m1/mlx2/run/gather-sdpa"),
            ("paged-decode", "evidence/m1/mlx2/run/paged-decode"),
        )
        present = True
        for _setting, rel in pairs:
            for bit in ("8bit", "4bit"):
                if not resolve("%s/%s-judgement.txt" % (rel, bit)).is_file():
                    present = False
        if not present:
            if fails:
                return "fail", "; ".join(fails)
            return "absent", "judgement files are absent"
        # Exit 1 is the recorded scientific FAIL, not a kit failure.
        # A refusal (exit 2) or a PASS disagrees with the committed README.
        readme = resolve("evidence/m1/mlx2/run/README.txt")
        no_numpy = []
        for setting, rel in pairs:
            args = [
                sys.executable,
                str(REPO / "scripts/verify/pr_mlx2.py"),
                "verdict",
                str(resolve("%s/8bit-judgement.txt" % rel)),
                str(resolve("%s/4bit-judgement.txt" % rel)),
            ]
            proc = subprocess.run(args, capture_output=True, text=True)
            out = proc.stdout
            err = proc.stderr
            if "No module named 'numpy'" in err or 'No module named "numpy"' in err:
                # The verdict reader imports numpy. A Python without it cannot
                # re-derive the verdict. That is NOT RUN, not a disagreement.
                no_numpy.append(setting)
                continue
            if proc.returncode == 2 or "PR-MLX-2 FAIL" not in out:
                fails.append("%s verdict disagrees with the committed FAIL (%s)" % (setting, err.strip() or out.strip().splitlines()[-1:]))
            if ("8bit %s FAIL" % setting) not in out or ("4bit %s PASS" % setting) not in out:
                fails.append("%s verdict is not 8bit FAIL and 4bit PASS" % setting)
        if readme.is_file() and "PR-MLX-2 FAIL" not in readme.read_text():
            fails.append("README.txt does not record PR-MLX-2 FAIL")
        if fails:
            return "fail", "; ".join(fails)
        missing = report["missing"] if report else 0
        if no_numpy:
            return "ok", "verdict reader NOT RUN (no numpy) on %s; hashes checked, %d absent" % (",".join(no_numpy), missing)
        return "ok", "verdict FAIL on both reads (logits absent: %d hashes not checked)" % missing

    if rid == "R-030":
        report = check_sums("evidence/m1/mlx3/run/SHA256SUMS")
        if report is None:
            return "absent", "run files are absent"
        if report["fail"]:
            return "fail", report["fail"]
        bad = recheck_mlx3_run("evidence/m1/mlx3/run")
        if bad:
            return "fail", bad
        no_numpy = []
        for setting in ("gather-sdpa", "paged-decode"):
            files = [resolve("evidence/m1/mlx3/run/%s/%s-judgement.txt" % (setting, bit)) for bit in ("8bit", "4bit")]
            if not all(f.is_file() for f in files):
                return "absent", "judgement files are absent"
            args = [sys.executable, str(REPO / "scripts/verify/pr_mlx3_judge.py"), "verdict"] + [str(f) for f in files]
            proc = subprocess.run(args, capture_output=True, text=True)
            if "No module named 'numpy'" in proc.stderr:
                no_numpy.append(setting)
                continue
            want = ["%s %s PASS (old PASS, held-out PASS)" % (bit, setting) for bit in ("8bit", "4bit")] + ["PR-MLX-3 PASS"]
            if proc.returncode != 0 or proc.stdout.splitlines() != want:
                return "fail", "%s verdict disagrees with the committed PASS (%s)" % (setting, proc.stderr.strip() or proc.stdout.strip())
        if no_numpy:
            return "ok", "verdict reader NOT RUN (no numpy) on %s; hashes checked, %d absent" % (",".join(no_numpy), report["missing"])
        return "ok", "verdict PASS on both reads (logits absent: %d hashes not checked)" % report["missing"]

    if rid == "R-035":
        # S-6: the certified reader is run again on the committed sitting; its output must be the committed summary.
        base = resolve("evidence/m1/inf1/sitting")
        summary = base / "summary.txt"
        if not (base / "raw.jsonl").is_file() or not summary.is_file():
            return "absent", "the sitting's files are absent"
        proc = subprocess.run([sys.executable, "-I", str(REPO / "scripts/bench/inf1_read.py"), str(base)],
                              capture_output=True, text=True)
        if proc.returncode != 0 or proc.stdout != summary.read_text():
            return "fail", "summary.txt is not what inf1_read.py reads from the committed sitting"
        verdicts = [l for l in proc.stdout.splitlines() if " against " in l]
        if "180 of 180 cell-rounds stand" not in proc.stdout or len(verdicts) != 72:
            return "fail", "the sitting no longer has 180 standing cell-rounds and 72 verdicts"
        losses = sum(l.endswith(" LOSS") for l in verdicts)
        return "ok", "summary taken again from raw.jsonl; %d of 72 verdicts LOSS" % losses

    if rid == "R-034":
        # R-030's re-check and verdict on the served prefill schedule, then the ids against the server's replies.
        base, setting = "evidence/m1/s2b", "paged-decode-served"
        report = check_sums(base + "/SHA256SUMS")
        if report is None:
            return "absent", "run files are absent"
        bad = report["fail"] or recheck_mlx3_run(base, (setting,))
        if bad:
            return "fail", bad
        for bit in ("8bit", "4bit"):
            proc = subprocess.run([sys.executable, "-I", str(REPO / "scripts/verify/s2b_served_ids.py"),
                                   str(resolve("%s/%s/%s-ours-A.txt" % (base, setting, bit))),
                                   str(resolve("evidence/m1/s2/%s-raw.txt" % bit))], capture_output=True, text=True)
            if proc.returncode != 0:
                return "fail", "%s: %s" % (bit, (proc.stdout + proc.stderr).strip().splitlines()[-1:])
        files = [str(resolve("%s/%s/%s-judgement.txt" % (base, setting, bit))) for bit in ("8bit", "4bit")]
        proc = subprocess.run([sys.executable, str(REPO / "scripts/verify/pr_mlx3_judge.py"), "verdict"] + files,
                              capture_output=True, text=True)
        if "No module named 'numpy'" in proc.stderr:
            return "ok", "verdict reader NOT RUN (no numpy); hashes and served ids checked, %d absent" % report["missing"]
        if proc.returncode != 0 or proc.stdout.splitlines()[-1:] != ["PR-MLX-3 PASS"]:
            return "fail", "verdict disagrees with the committed PASS (%s)" % (proc.stderr.strip() or proc.stdout.strip())
        return "ok", "verdict PASS and 26 of 26 cases fed the served ids (logits absent: %d hashes not checked)" % report["missing"]

    if rid == "R-033":
        # The verdict is taken again from the raw replies and times, and its lines must be in the committed report.
        for q in ("8bit", "4bit"):
            raw, report = (resolve("evidence/m1/s2/%s-%s.txt" % (q, n)) for n in ("raw", "report"))
            if not raw.is_file() or not report.is_file():
                return "absent", "the run files of %s are absent" % q
            proc = subprocess.run([sys.executable, str(REPO / "scripts/verify/s2_accept.py"), str(raw), str(REPO), q],
                                  capture_output=True, text=True)
            if proc.returncode != 0 or not proc.stdout.endswith("verdict: PASS\n"):
                return "fail", "%s: %s" % (q, (proc.stdout + proc.stderr).strip().splitlines()[-2:])
            said = report.read_text()
            if "verify-run: verified;" not in said:
                return "fail", "%s: the report has no verified replay" % q
            for line in proc.stdout.splitlines():
                if line.startswith("stream ") and line not in said:
                    return "fail", "%s: not what the report says: %s" % (q, line)
        return "ok", "both verdicts taken again from the raw replies and token times"

    if rid in ("R-031", "R-032"):
        # The reader is run again on the committed samples and steps; its output must be the committed summary.
        base = "evidence/m1/k11-arms" if rid == "R-031" else "evidence/m1/bytes/condense"
        files = [resolve("%s/%s" % (base, n)) for n in ("bus.log", "runs.log", "summary.txt")]
        if not all(f.is_file() for f in files):
            return "absent", "the sitting's files are absent"
        with tempfile.TemporaryDirectory() as d:
            for f in files[:2]:
                shutil.copy(f, d)
            proc = subprocess.run([sys.executable, str(REPO / "scripts/bench/bus_share.py"), d, "paged-decode"],
                                  capture_output=True, text=True)
        if proc.returncode != 0 or proc.stdout != files[2].read_text():
            return "fail", "summary.txt is not what bus_share.py reads from the committed logs"
        ms = {}
        for line in proc.stdout.splitlines():
            t = line.split()
            if t and t[0].endswith(("-8bit", "-4bit")):
                ms[t[0]] = t[1]
            if line.startswith("tokens of paged-decode") and not line.endswith("first 768 of 768"):
                return "fail", "an arm's tokens part from main's: " + line
        for arm, v in ms.items():
            if rid == "R-031" and v not in row["claim"]:
                return "fail", "%s %s ms is not in the row" % (arm, v)
        if rid == "R-032":
            for arm in ("scale-table", "token-only"):
                for q in ("8bit", "4bit"):
                    if ms["paged-decode,%s-%s" % (arm, q)] not in row["claim"]:
                        return "fail", "%s %s is not in the row" % (arm, q)
            for q in ("8bit", "4bit"):
                scan = resolve("evidence/m1/bytes/dup-scan/%s-summary.txt" % q)
                if not scan.is_file():
                    return "absent", "the duplicate scan is absent"
                if "exact duplicates: 0 sets" not in scan.read_text() or "cosine over 0.99: 0;" not in scan.read_text():
                    return "fail", "%s duplicate scan does not say what the row says" % q
        return "ok", "summary re-read from the committed logs; %d arms, tokens equal main's" % len(ms)

    if rid == "R-024":
        receipt = resolve("evidence/mem3/run/receipt.txt")
        edges = resolve("evidence/mem3/graphs/code-atoma-engineering-lab.edges")
        reader = resolve("evidence/mem3/run/reader.txt")
        if not receipt.is_file() or not edges.is_file() or not reader.is_file():
            return "absent", "mem3 run files are absent"
        digest = sha256_file(edges)
        if digest not in receipt.read_text():
            return "fail", "the edge file sha256 is not the one the receipt names"
        body = reader.read_text()
        for line in (
            "graph code-atoma-engineering-lab excluded component_nodes 16",
            "K-CODE undetermined present 1 of 10",
            "K-MIND undetermined",
            "status NOT-MEASURED",
        ):
            if line not in body:
                return "fail", "reader.txt does not contain %s" % line
        return "ok", "edge sha256 matches the receipt; the 16-node component is excluded"

    if rid == "R-029":
        raw = resolve("evidence/mem/signature/raw.txt")
        reading = resolve("evidence/mem/signature/reading.txt")
        sums = check_sums("evidence/mem/signature/SHA256SUMS")
        if not raw.is_file() or not reading.is_file() or sums is None:
            return "absent", "signature files are absent"
        if sums["fail"]:
            return "fail", sums["fail"]
        edges = resolve("evidence/mem3/graphs/code-elle-worker.edges")
        body = raw.read_text()
        if ("edge_file_sha256 %s" % sha256_file(edges)) not in body:
            return "fail", "raw.txt was not fitted on the committed elle-worker edge file"
        fits = [l for l in body.splitlines() if l.startswith("fit a ")]
        if len(fits) != 25:
            return "fail", "raw.txt holds %d fits, want 25" % len(fits)
        text = reading.read_text()
        for line in (
            "best a 8 flat 0",
            "vs_flat a 8 preferred to flat",
            "owner_bet mixed_curvature FAILS",
            "note best split has 5 not-converged fits",
        ):
            if line not in text:
                return "fail", "signature/reading.txt does not contain %s" % line
        return "ok", "25 fits on the committed edge file; reader says all-hyperbolic best, bet FAILS"

    if rid == "R-028":
        receipt = resolve("evidence/mem3/run-v4/receipt.txt")
        reader = resolve("evidence/mem3/run-v4/reader.txt")
        sums = check_sums("evidence/mem3/graphs/SHA256SUMS")
        if not receipt.is_file() or not reader.is_file() or sums is None:
            return "absent", "mem3 run-v4 files are absent"
        if sums["fail"]:
            return "fail", sums["fail"]
        body = receipt.read_text()
        gdir = resolve("evidence/mem3/graphs/code-elle-worker.edges").parent
        for edges in sorted(gdir.glob("code-*.edges")):
            if sha256_file(edges) not in body:
                return "fail", "%s sha256 is not the one the receipt names" % edges.name
        text = reader.read_text()
        for line in (
            "graph code-elle-worker component_nodes 392 reading TREE-LIKE",
            "K-CODE open",
            "K-MIND undetermined",
            "status NOT-MEASURED",
        ):
            if line not in text:
                return "fail", "run-v4/reader.txt does not contain %s" % line
        return "ok", "ten edge files match SHA256SUMS and the receipt; reader says K-CODE open"

    if rid == "R-023":
        report = check_sums("evidence/m1/bytes/SHA256SUMS")
        if report is None:
            return "absent", "evidence/m1/bytes/SHA256SUMS is absent"
        if report["fail"]:
            fails.append(report["fail"])
        for bits, tag in ((8, "8bit"), (4, "4bit")):
            tsv = resolve("evidence/m1/bytes/%s-per-tensor.tsv" % tag)
            totals = resolve("evidence/m1/bytes/%s-totals.txt" % tag)
            if not tsv.is_file() or not totals.is_file():
                if not fails:
                    return "absent", "%s histogram or totals absent" % tag
                continue
            fig = entropy_from_tsv(tsv, bits)
            if fig is None:
                fails.append("%s histogram does not sum to its code counts" % tag)
                continue
            body = totals.read_text()
            field = totals_field(body, "entropy_one_table_all_tensors")
            per = totals_field(body, "entropy_one_table_per_tensor")
            if field is None or per is None:
                fails.append("%s-totals.txt has no entropy line" % tag)
                continue
            if format(fig["bits_all"], ".6f") != field[0] or fig["bytes_all"] != field[1]:
                fails.append(
                    "%s order-0 %s bits / %d B disagrees with totals %s / %d"
                    % (tag, format(fig["bits_all"], ".6f"), fig["bytes_all"], field[0], field[1])
                )
            if format(fig["bits_per"], ".6f") != per[0] or fig["bytes_per"] != per[1]:
                fails.append("%s per-tensor floor disagrees with totals" % tag)
            if f"{fig['bytes_all']:,}" not in row["claim"] or f"{fig['stored']:,}" not in row["claim"]:
                fails.append("%s floor %s of %s is not the figure the row states" % (tag, f"{fig['bytes_all']:,}", f"{fig['stored']:,}"))
            if abs(fig["bits_all"] - fig["bits_per"]) >= 0.01:
                fails.append("%s per-tensor change is not under 0.01 bit" % tag)
            if fig["tensors"] != 187 or fig["codes"] != 751894528:
                fails.append("%s tensors=%d codes=%d, the row states 187 and 751894528" % (tag, fig["tensors"], fig["codes"]))
        if fails:
            return "fail", "; ".join(fails)
        return "ok", "SHA256SUMS %d files; order-0 floors recomputed from the histograms" % report["ok"]

    return "none", ""


def main():
    rows = load_ledger()
    # Append-only ledger: the rows must be R-001 to R-<n> in order, no gap.
    want = ["R-%03d" % i for i in range(1, len(rows) + 1)]
    got = [r["id"] for r in rows]
    if not rows or got != want:
        print("FAIL ledger rows are %s, want R-001 through R-%03d in order" % (",".join(got), len(rows)))
        return 1
    for row in rows:
        if not row["label"].startswith("MEASURED"):
            print("FAIL %s label does not begin with MEASURED" % row["id"])
            return 1

    n_ok = n_m1 = n_nr = 0
    failed = False
    for row in rows:
        rid = row["id"]
        m1 = needs_m1(row)
        status, detail = check_row(row)
        if status == "ok" and "NOT RUN (no numpy)" in detail and os.environ["ATOMA_VERDICTS"]:
            status = "fail"
        if status == "fail":
            print("FAIL %s %s" % (rid, detail))
            failed = True
        elif status == "ok":
            print("OK %s %s" % (rid, detail))
            n_ok += 1
        elif status == "absent" and not m1:
            print("NOT RUN %s %s" % (rid, detail))
            n_nr += 1
        elif status == "none" and not m1:
            print("NOT RUN %s no hash, count, or reader figure can be recomputed from the tree" % rid)
            n_nr += 1
        if m1:
            print("M1 %s %s" % (rid, command_of(row["reproduce"])))
            n_m1 += 1
    print("re-derived: %d" % n_ok)
    print("M1: %d" % n_m1)
    print("NOT RUN: %d" % n_nr)
    return 1 if failed else 0


sys.exit(main())
PY
