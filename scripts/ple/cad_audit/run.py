"""Judge a delivered STEP and STL against a drawing, offline.

  python3 -B scripts/ple/cad_audit/run.py --drawing FILE --step FILE --stl FILE --out NEW_DIR
  python3 -B scripts/ple/cad_audit/run.py --self-test --out NEW_DIR

Exit codes: 0 pass, 1 fail, 3 review, 2 wrong use. A self-test exits 0 only if
every case gives its expected verdict for its expected reason, twice.
Provenance: written here for the om-ple CAD acceptance workstream, 2026-12-31.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import signal
import stat
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import drawing  # noqa: E402
import judge    # noqa: E402

VERSION = "1"
LIMITS = dict(file_bytes=64 * 2**20, drawing_bytes=2**20, wall_s=60, cpu_s=60, memory_bytes=3 * 2**30,
              answer_bytes=32 * 2**20)
EXIT = {"pass": 0, "fail": 1, "review": 3}


def take(path, limit):
    """Read a regular file once. What was hashed is what is measured."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    except FileNotFoundError:
        return None, "missing", "no such file"
    except OSError as fault:
        return None, "not_a_file", fault.strerror
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        return None, "not_a_file", "not a regular file"
    with os.fdopen(fd, "rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        return None, "limit", f"larger than {limit} bytes"
    return data, None, None


def resident(pid):
    """Memory in use, for systems that do not hold a process to RLIMIT_AS."""
    try:
        with open(f"/proc/{pid}/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, IndexError, ValueError):
        pass
    if Path("/proc/self/statm").exists():
        return 0
    try:
        told = subprocess.run(["/bin/ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, timeout=5)
        return int(told.stdout or 0) * 1024
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return 0


def _limits(limits):
    def lower(kind, value):
        _, hard = resource.getrlimit(kind)
        value = value if hard == resource.RLIM_INFINITY else min(value, hard)
        try:
            resource.setrlimit(kind, (value, value))
        except (ValueError, OSError):
            pass  # macOS refuses RLIMIT_AS; the parent watches memory there
    lower(resource.RLIMIT_CORE, 0)
    lower(resource.RLIMIT_CPU, limits["cpu_s"])
    lower(resource.RLIMIT_AS, limits["memory_bytes"])
    lower(resource.RLIMIT_FSIZE, limits["answer_bytes"])


def reader(name, data, limits=LIMITS):
    """Run one reader on a copy of the bytes, in an empty folder, and stop it at its limits."""
    with tempfile.TemporaryDirectory(prefix="cad-audit-") as box:
        given, answer = Path(box, "given.bin"), Path(box, "answer.json")
        given.write_bytes(data)
        env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "HOME": box, "TMPDIR": box, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        start, over, high = time.monotonic(), None, 0
        child = subprocess.Popen([sys.executable, "-I", "-B", str(HERE / name), str(given), str(answer)], cwd=box, env=env,
                                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 start_new_session=True, preexec_fn=lambda: _limits(limits))
        try:
            while child.poll() is None:
                high = max(high, resident(child.pid))
                if time.monotonic() - start > limits["wall_s"]:
                    over = f"stopped after {limits['wall_s']} s"
                elif high > limits["memory_bytes"]:
                    over = f"stopped above {limits['memory_bytes']} bytes of memory"
                if over:
                    break
                time.sleep(0.02)
        finally:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            code = child.wait()
        cost = dict(seconds=round(time.monotonic() - start, 3), peak_bytes_seen=high)
        if over or code == -signal.SIGXCPU:
            return dict(ok=False, code="limit", message=over or f"stopped after {limits['cpu_s']} s of processor time"), cost
        if code or not answer.exists():
            return dict(ok=False, code="reader_failed", message=f"the reader ended with code {code}"), cost
        return json.loads(answer.read_text()), cost


def versions():
    out = {"python": platform.python_version(), "platform": platform.platform(), "cad_audit": VERSION}
    for name in ("cadquery-ocp", "cadquery"):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


# A file that is absent or broken is a failed delivery. A file that could not be
# measured here is not known to be wrong, and never passes.
SEVERITY = {"missing": "fail", "not_a_file": "fail", "corrupt": "fail", "limit": "review", "dependency": "review", "reader_failed": "review"}


def assess(drawing_path, step_path, stl_path, limits=LIMITS):
    start = time.monotonic()
    c, inputs, measured, mine, costs = judge.Checks(), {}, {}, {}, {}
    data, code, why = take(drawing_path, limits["drawing_bytes"])
    d = None
    if data is not None:
        inputs["drawing"] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        try:
            d = drawing.parse(data.decode("utf-8"))
        except (drawing.Unsupported, UnicodeDecodeError) as fault:
            code, why = "unsupported", str(fault)
    c.add("drawing", "drawing", "pass" if d else "review", f"drawing_{code}", None, None, None, why or "read and understood")
    for src, path, name, check in (("step", step_path, "read_step.py", judge.step), ("stl", stl_path, "read_stl.py", judge.stl)):
        data, code, why = take(path, limits["file_bytes"])
        if data is not None:
            inputs[src] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
            answer, costs[src] = reader(name, data, limits)
            if answer["ok"]:
                measured[src] = answer["measured"]
            else:
                code, why = answer["code"], answer["message"]
        c.add(src, "file", SEVERITY[code] if code else "pass", f"{src}_{code}", None, None, None, why or "read")
        if d and src in measured:
            mine[src] = check(c, d, measured[src])
    if mine.get("step") is not None and mine.get("stl") is not None:
        judge.agree(c, d, measured["step"], measured["stl"], mine["step"], mine["stl"])
    status = judge.verdict(c.rows)
    return dict(schema="ple-cad-audit-result/1", status=status,
                reasons=sorted({r["code"] for r in c.rows if r["status"] == "fail"}),
                review_reasons=sorted({r["code"] for r in c.rows if r["status"] == "review"}),
                units=dict(length="mm", volume="mm3"),
                assumptions=["STEP lengths are converted to mm from the unit the file declares",
                             "STL has no unit; its numbers are read as mm",
                             "STL wall corners lie on the true surface; the chord error is measured and limited"],
                checks=c.rows, measured=measured, inputs=inputs, limits=limits, numeric_allowance_mm=judge.ALLOW,
                versions=versions(), runtime=dict(seconds=round(time.monotonic() - start, 3), readers=costs))


def new_folder(path):
    out = Path(path).resolve()
    if any((p / ".git").exists() for p in out.parents):
        print("run.py: --out must be outside a git checkout", file=sys.stderr)
        raise SystemExit(2)
    try:
        out.mkdir(parents=False)
    except OSError as fault:
        print(f"run.py: --out must be a new folder in an existing one: {fault.strerror}", file=sys.stderr)
        raise SystemExit(2) from None
    return out


def write(path, value):
    path.write_text(json.dumps(value, indent=1, allow_nan=False) + "\n")


def main():
    p = argparse.ArgumentParser(description="Offline acceptance of a STEP and STL against a drawing.")
    p.add_argument("--self-test", action="store_true")
    for name in ("--drawing", "--step", "--stl"):
        p.add_argument(name)
    p.add_argument("--out", required=True, help="a new folder outside git")
    p.add_argument("--only", help="with --self-test, run the cases whose name holds this text")
    a = p.parse_args()
    files = (a.drawing, a.step, a.stl)
    if a.self_test == any(files) or not (a.self_test or all(files)):
        p.error("give --self-test, or all of --drawing, --step and --stl")
    if a.only and not a.self_test:
        p.error("--only goes with --self-test")
    out = new_folder(a.out)
    if a.self_test:
        import selftest
        return selftest.run(out, assess, versions(), a.only)
    result = assess(*files)
    write(out / "result.json", result)
    print(result["status"], *result["reasons"], *result["review_reasons"])
    return EXIT[result["status"]]


if __name__ == "__main__":
    sys.exit(main())
