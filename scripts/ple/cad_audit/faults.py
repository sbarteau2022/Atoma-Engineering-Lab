"""Break the checker one line at a time and see whether the self-test notices.

  python3 -B scripts/ple/cad_audit/faults.py --out NEW_DIR

Each fault is one replacement in a copy of the sources. Every case is judged by
the broken copy; a reader's answer is kept, so an unbroken reader runs once.
A fault no case notices is printed as MISSED and the exit code is 1.
Provenance: written here for the om-ple CAD acceptance workstream, 2026-12-31.
"""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
J, S, M, R, D = "judge.py", "read_step.py", "read_stl.py", "run.py", "drawing.py"
FAULTS = [
    (J, 'good = value is not None and lo - slack <= value <= hi + slack', 'good = value is not None and lo - slack <= value'),
    (J, 'good = value is not None and lo - slack <= value <= hi + slack', 'good = value is not None and value <= hi + slack'),
    (J, '"step": 1e-6', '"step": 0.011'),
    (J, '"stl": 1e-4', '"stl": 0.011'),
    (J, '2 * math.dist(h["centre"], f["centre"]), 0.0', 'math.dist(h["centre"], f["centre"]), 0.0'),
    (J, 'rough = f["chord_error"] > d["chord"]', 'rough = False'),
    (J, 'flat = rough and f["uneven"] > 3', 'flat = False'),
    (J, 'f["misfit"] <= ON_ARC else', 'True else'),
    (J, 'f["round_share"], 1.0, 1.0', '1.0, 1.0, 1.0'),
    (J, 'whole = abs(f["z"][0] - zlo) <= ALLOW["stl"] and', 'whole = True or'),
    (J, '"fail" if hits else "pass"', '"pass"'),
    (J, 'top = h["face"] == "+z"', 'top = True'),
    (J, '"pass" if opens else "fail"', '"pass"'),
    (J, 'if None in first:', 'if False:'),
    (J, 'deep = [abs(mouth - z) for z in first] + [f["z"][1] - f["z"][0]]', 'deep = [h["depth"]["nominal"]]'),
    (J, 'if hint:', 'if False:'),
    (J, 'c.within(src, f"size {a}"', 'c.within(src, f"size {a}" if a != "z" else "skip"'),
    (J, '(lo[i] + hi[i]) / 2, -d["datum_tolerance"]', '0.0, -d["datum_tolerance"]'),
    (J, 'k["misfit"] <= 4 * ON_ARC', 'True'),
    (J, 'if k["chord_error"] <= d["chord"]', 'if True'),
    (J, 'c.add(src, h["id"], soft, "hole_missing"', 'c.add(src, h["id"], "pass", "hole_missing"'),
    (J, 'c.add(src, "undrawn opening", "fail"', 'c.add(src, "undrawn opening", "pass"'),
    (J, '"undrawn_feature", m["unexplained"], []', '"undrawn_feature", [], []'),
    (J, 'c.within(src, "volume closure", "volume", m["volume"] - want', 'c.within(src, "volume closure", "volume", 0.0'),
    (J, '"body_count", m["bodies"], 1, "solids', '"body_count", 1, 1, "solids'),
    (J, '"body_count", m["bodies"], 1, "groups', '"body_count", 1, 1, "groups'),
    (J, '"loose_geometry", m["loose"], 0', '"loose_geometry", 0, 0'),
    (J, '"invalid_solid", m["valid"], True', '"invalid_solid", True, True'),
    (J, '"step_repaired", m["reader_notes"], []', '"step_repaired", [], []'),
    (J, 'if m["brep_tolerance"] <= SLACK_BREP', 'if True'),
    (J, '"unsupported_surface", m["unsupported"], []', '"unsupported_surface", [], []'),
    (J, 'if m["open_edges"] or m["crowded_edges"]:', 'if m["crowded_edges"]:'),
    (J, 'soft = m["closes_when_welded"]', 'soft = True'),
    (J, 'if m["volume"] <= 0:\n        c.add("stl"', 'if False:\n        c.add("stl"'),
    (J, '"normals_disagree", m["normals_against"], 0', '"normals_disagree", 0, 0'),
    (J, 'if abs(x - y) <= room + near', 'if True'),
    (J, 'return "fail" if "fail" in states else', 'return'),
    (J, 'math.dist(h["centre"], f["centre"]) <= h["diameter"]["nominal"] / 2)', 'True)'),
    (S, 'if bad:', 'if False:'),
    (S, 'inward = n[0]', 'inward = True or n[0]'),
    (S, 'w["area"] += area', 'w["area"] = 2 * math.pi * c.Radius() * sum(b - a for a, b in runs(w["spans"]))'),
    (S, 'if tangent < NEAR and abs(', 'if tangent < NEAR or abs('),
    (S, 'other.append(f"plane near', 'str(f"plane near'),
    (S, 'other.append(f"{name} near', 'str(f"{name} near'),
    (S, 'unsupported.append(', 'str('),
    (M, 'if n >= 0 and len(data) == 84 + 50 * n:', 'if n >= 0 and len(data) >= 84 + 50 * n:'),
    (M, 'if not all(map(math.isfinite, p)) or', 'if False and'),
    (M, 'opened = sum(1 for (a, b) in count if (b, a) not in count)', 'opened = 0'),
    (M, 'crowded = sum(1 for n in count.values() if n > 1)', 'crowded = 0'),
    (M, 'strange.append(f"slanted', 'str(f"slanted'),
    (M, 'if off > ROUND * r:', 'if False:'),
    (M, 'chord_error=r * (1 - math.cos(max(t) / 2))', 'chord_error=0.0'),
    (R, 'if not stat.S_ISREG(os.fstat(fd).st_mode):', 'if False:'),
    (R, ' | os.O_NOFOLLOW', ''),
    (R, 'if len(data) > limit:', 'if False:'),
    (R, 'if time.monotonic() - start > limits["wall_s"]:', 'if False:'),
    (R, 'lower(resource.RLIMIT_AS, limits["memory_bytes"])', 'pass'),
    (R, '"limit": "review"', '"limit": "pass"'),
    (R, '"missing": "fail"', '"missing": "review"'),
    (D, 'if missing or extra:', 'if missing:'),
    (D, 'if raw["units"] != "mm":', 'if False:'),
]
# Broken here, the part is still refused by a second check of the same reader.
COVERED = [
    (M, 'strange += [f"{n} level', '[f"{n} level', "a ledge has a wall of part height, which is refused as a wall"),
    (S, 'if not data.rstrip().endswith(b"END-ISO-10303-21;"):', 'if False:', "OpenCascade refuses a file without its last line"),
]


def judge_all(box, table, kept):
    """Run in a process of its own, with the broken sources first on the path."""
    sys.path.insert(0, str(box))
    import run
    import selftest
    real = run.reader

    def reader(name, data, limits=run.LIMITS):
        source = (box / name).read_bytes() + (box / "run.py").read_bytes()
        key = hashlib.sha256(source + data + repr(sorted(limits.items())).encode()).hexdigest()
        path = kept / key
        if not path.exists():
            path.write_bytes(pickle.dumps(real(name, data, limits)))
        return pickle.loads(path.read_bytes())
    run.reader = reader
    noticed = []
    for case in pickle.loads(table.read_bytes()):
        try:
            row = selftest.one(table.parent / "cases" / case[0], run.assess, case, run.LIMITS)
            if not row["as_expected"]:
                noticed.append((case[0], row["false_accept"]))
        except Exception as fault:  # a crash is noticed too
            noticed.append((f"{case[0]} ({type(fault).__name__})", 0))
    print(json.dumps(noticed))


def main():
    p = argparse.ArgumentParser(description="Planted faults for the CAD acceptance checker.")
    p.add_argument("--out", required=True)
    p.add_argument("--judge", nargs=2, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.judge:
        return judge_all(Path(a.judge[0]), Path(a.judge[1]), Path(a.out))
    sys.path.insert(0, str(HERE))
    from run import new_folder, write
    import fixtures
    out = new_folder(a.out)
    (out / "cases").mkdir()
    (out / "kept").mkdir()
    table = out / "table"
    table.write_bytes(pickle.dumps(fixtures.build(out / "cases", (HERE / "plate.json").read_bytes())))
    rows = []
    for i, (name, old, new) in enumerate([(J, "", "")] + FAULTS + [c[:3] for c in COVERED]):
        box = out / "source"
        shutil.rmtree(box, ignore_errors=True)
        box.mkdir()
        for f in (J, S, M, R, D, "selftest.py", "plate.json"):
            shutil.copy(HERE / f, box)
        text = (box / name).read_text()
        if old:
            if text.count(old) != 1:
                raise SystemExit(f"faults.py: fault {i} no longer fits {name}: {old}")
            (box / name).write_text(text.replace(old, new))
        done = subprocess.run([sys.executable, "-B", str(HERE / "faults.py"), "--judge", str(box), str(table), "--out", str(out / "kept")],
                              capture_output=True, text=True)
        noticed = json.loads(done.stdout) if done.returncode == 0 else [["the checker does not start", 0]]
        if i == 0:
            if noticed:
                raise SystemExit(f"faults.py: the unbroken checker is noticed by {noticed}")
            continue
        rows.append(dict(fault=i, file=name, old=old, new=new, noticed_by=len(noticed), false_accepts=sum(n[1] for n in noticed), cases=[n[0] for n in noticed]))
        print(f"{'noticed' if noticed else 'MISSED '} {i:2} {name:13} by {len(noticed):2}, {rows[-1]['false_accepts']:2} false accepts  {(new or old).strip()[:90]!r}", flush=True)
    missed = [r["fault"] for r in rows[:len(FAULTS)] if not r["noticed_by"]]
    write(out / "result.json", dict(faults=len(FAULTS), missed=missed, covered=[c[3] for c in COVERED], rows=rows))
    print(f"{len(FAULTS)} faults, {len(missed)} missed; {len(COVERED)} more covered by a second check")
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
