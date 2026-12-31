"""Try a design against its loads, its limits and its bad days, offline. Standard library only.

  python3 -B scripts/ple/scenarios/run.py --case FILE --out NEW_DIR
  python3 -B scripts/ple/scenarios/run.py --self-test --out NEW_DIR

Exit codes: 0 pass, 1 fail, 3 review, 2 wrong use. Accept on 0 only.
Provenance: written here for the om-ple scenario bench, 2026-12-31.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import signal
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench            # noqa: E402
import quantity as qn   # noqa: E402

BYTES, SECONDS = 2 * 2**20, 120
EXIT = {"pass": 0, "fail": 1, "review": 3}


class Late(Exception):
    pass


def _late(*_):
    raise Late


def plain(x):
    """JSON holds no infinity."""
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    return [plain(v) for v in x] if isinstance(x, (list, tuple)) else x


def assess(data, seconds=SECONDS):
    """The verdict on the bytes of a case. A case that cannot be read or worked is review."""
    start = time.monotonic()
    old = signal.signal(signal.SIGALRM, _late)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        if len(data) > BYTES:
            raise qn.Refused(f"over {BYTES} bytes")
        r = bench.judge(bench.load(data.decode("utf-8")))
    except Late:
        r = refused("too_slow", f"stopped after {seconds} s")
    except (qn.Refused, UnicodeDecodeError) as fault:
        r = refused("case_refused", str(fault))
    except (KeyError, TypeError, ValueError, AttributeError, IndexError, OverflowError, ZeroDivisionError, RecursionError) as fault:
        r = refused("case_refused", f"{type(fault).__name__}: {fault}")
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
    return plain(dict(schema="ple-scenario-result/1", **r, units="SI: m, kg, s, K, N, Pa", sha256=hashlib.sha256(data).hexdigest(),
                      python=platform.python_version(), seconds=round(time.monotonic() - start, 3)))


def refused(code, why):
    return dict(status="review", reasons=[], review_reasons=[code], fails_first=None, runs=0,
                checks=[dict(item="case", status="review", code=code, measured=None, allowed=None, evidence=why[:500])])


def new_folder(path):
    out = Path(path).resolve()
    if any((p / ".git").exists() for p in out.parents):
        print("run.py: --out must be outside a git checkout", file=sys.stderr)
        raise SystemExit(2)
    try:
        out.mkdir()
    except OSError as fault:
        print(f"run.py: --out must be a new folder in an existing one: {fault.strerror}", file=sys.stderr)
        raise SystemExit(2) from None
    return out


def write(path, value):
    path.write_text(json.dumps(value, indent=1, allow_nan=False) + "\n")


def main():
    p = argparse.ArgumentParser(description="Work the scenarios of a design and hold them to its limits.")
    p.add_argument("--case")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--out", required=True, help="a new folder outside git")
    a = p.parse_args()
    if bool(a.case) == a.self_test:
        p.error("give --case or --self-test")
    if a.self_test:
        import selftest
        return selftest.run(new_folder(a.out), assess, write)
    try:
        with Path(a.case).open("rb") as source:
            data = source.read(BYTES + 1)
    except OSError as fault:
        p.error(f"--case: {fault.strerror}")
    out = new_folder(a.out)
    r = assess(data)
    if len(data) > BYTES:
        r["sha256"] = None  # only a prefix was read
    write(out / "result.json", r)
    print(r["status"], *r["reasons"], *r["review_reasons"], *([f"(first to fail: {r['fails_first']})"] if r["fails_first"] else []))
    return EXIT[r["status"]]


if __name__ == "__main__":
    sys.exit(main())
