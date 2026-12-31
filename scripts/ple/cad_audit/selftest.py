"""Run every synthetic case twice and compare with what it must give.
Provenance: written here for the om-ple CAD acceptance workstream, 2026-12-31.
"""
import csv
import json
from pathlib import Path
import time

SEEN = 2e-4  # mm, how close a measured value must be to the one worked out by hand


def steady(result):
    """All of a result but its times and memory."""
    return json.dumps({k: v for k, v in result.items() if k != "runtime"}, sort_keys=True)


def number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def one(box, assess, expected, limits):
    name, group, want, fails, reviews, seen, options = expected
    files = (box / "drawing.json", box / "part.step", box / "part.stl")
    limits = {**limits, **options.get("limits", {})}
    first, again = assess(*files, limits), assess(*files, limits)
    (box / "audit-result.json").write_text(json.dumps(first, indent=1, allow_nan=False) + "\n")
    faults = []
    if first["status"] != want:
        faults.append(f"verdict {first['status']}, expected {want}")
    if first["reasons"] != fails:
        faults.append(f"reasons {first['reasons']}, expected {fails}")
    if want != "fail" and first["review_reasons"] != reviews:
        faults.append(f"review reasons {first['review_reasons']}, expected {reviews}")
    if steady(first) != steady(again):
        faults.append("the second run differs")
    values = {(c["source"], c["item"]): number(c["measured"]) for c in first["checks"]}
    for key, value in seen.items():
        if values.get(key) is None or abs(values[key] - value) > SEEN:
            faults.append(f"{' '.join(key)} measured {values.get(key)}, expected {value}")
    failed = {(c["source"], c["item"]) for c in first["checks"] if c["status"] == "fail"}
    failed |= {(source, None) for source, _ in failed}
    for key in options.get("must_fail", ()):
        if key not in failed:
            faults.append(f"{key[0]} did not fail {key[1] or 'anything'}")
    if (box / "SUBMITTED_CODE_RAN").exists():
        faults.append("code beside the part was run")
    good = want == "pass"
    return dict(case=name, group=group, expected=want, observed=first["status"], as_expected=not faults,
                false_accept=int(not good and first["status"] == "pass"), false_reject=int(good and first["status"] == "fail"),
                review=int(first["status"] == "review"), reasons=" ".join(first["reasons"] + first["review_reasons"]),
                seconds=first["runtime"]["seconds"], seconds_again=again["runtime"]["seconds"], faults="; ".join(faults))


def run(out, assess, versions, only=None):
    from run import LIMITS, write
    start = time.monotonic()
    try:
        import fixtures
    except ImportError as fault:
        write(out / "result.json", dict(schema="ple-cad-audit-selftest/1", status="review", reasons=["dependency_missing"],
                                        message=str(fault), versions=versions))
        print(f"self-test not run: {fault}. It needs CadQuery 2.7.0.")
        return 3
    (out / "cases").mkdir()
    cases = fixtures.build(out / "cases", Path(__file__).with_name("plate.json").read_bytes())
    built = time.monotonic() - start
    cases = [c for c in cases if not only or only in c[0]]
    rows = []
    for c in cases:
        rows.append(one(out / "cases" / c[0], assess, c, LIMITS))
        r = rows[-1]
        print(f"{'ok  ' if r['as_expected'] else 'BAD '} {r['case']:36} {r['expected']:6} {r['observed']:6} {r['seconds']:6.2f} s  {r['reasons']}"
              + (f"\n     {r['faults']}" if r["faults"] else ""), flush=True)
    with (out / "coverage.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0] if rows else ["case"])
        w.writeheader()
        w.writerows(rows)
    wrong = [r["case"] for r in rows if not r["as_expected"]]
    total = {k: sum(r[k] for r in rows) for k in ("false_accept", "false_reject", "review")}
    want = {v: sum(r["expected"] == v for r in rows) for v in ("pass", "fail", "review")}
    ok = bool(rows) and not wrong
    write(out / "result.json", dict(schema="ple-cad-audit-selftest/1", status="pass" if ok else "fail", cases=len(rows), expected=want,
                                    totals=total, unexpected=wrong, only=only, rows=rows, versions=versions,
                                    runtime=dict(seconds=round(time.monotonic() - start, 1), building_parts=round(built, 1))))
    print(f"{len(rows)} cases twice: {want}, {total}, {len(wrong)} unexpected, {time.monotonic() - start:.0f} s")
    return 0 if ok else 1
