# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
"""Linux test chamber for the pinned Atoma refactoring corpus."""

import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PIN = "02a8182567969589f8188b31750d435e963c3b63ad630f9b95a9c24089bfef5a"


def snapshot(path):
    # The freeze crate explicitly checks whether the source is shallow.
    # Use a real standalone repository without host git configuration.
    path.mkdir()
    for args in (
        ["init", "--quiet", "--object-format=sha256"],
        ["fetch", "--quiet", "--no-tags", "--depth=1", ROOT.as_uri(), PIN],
        ["checkout", "--quiet", "--detach", PIN],
    ):
        subprocess.run(["git", *args], cwd=path, check=True)


def command(src, target, args):
    # No host home, credentials, network, writable sources, or inherited env.
    toolchain = Path(
        subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip()
    )
    registry = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")) / "registry"
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv"]
    for d in ["/usr", "/bin", "/lib", "/lib64", "/etc/alternatives"]:
        if Path(d).exists():
            cmd += ["--ro-bind", d, d]
    cmd += [
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--tmpfs",
        "/tmp",
        "--dir",
        "/tmp/home",
        "--dir",
        "/tmp/cargo",
        "--ro-bind",
        str(registry),
        "/tmp/cargo/registry",
        "--ro-bind",
        str(toolchain),
        "/rust",
        "--ro-bind",
        str(src),
        "/src",
        "--bind",
        str(target),
        "/build",
        "--chdir",
        "/src",
    ]
    env = {
        "HOME": "/tmp/home",
        "PATH": "/rust/bin:/usr/bin:/bin",
        "CARGO_HOME": "/tmp/cargo",
        "CARGO_TARGET_DIR": "/build",
        "CARGO_NET_OFFLINE": "true",
        "CARGO_BUILD_JOBS": "2",
        "CARGO_INCREMENTAL": "0",
        "CARGO_PROFILE_DEV_DEBUG": "0",
        "CARGO_PROFILE_TEST_DEBUG": "0",
        "RUST_TEST_THREADS": "2",
        "LANG": "C.UTF-8",
    }
    for k, v in env.items():
        cmd += ["--setenv", k, v]
    return cmd + ["--", "cargo", *args]


def run(src, target, args, timeout=600):
    try:
        proc = subprocess.run(
            command(src, target, args),
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=timeout,
            env={"PATH": "/usr/bin:/bin"},
        )
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    return proc.returncode == 0, proc.stdout


def tests(src, target, crate, bins):
    args = ["test", "--locked", "--offline", "-p", crate]
    for name in sorted(bins):
        args += ["--test", name]
    ok, log = run(src, target, args)
    names = passed_tests(log, len(bins))
    return ok and bool(names), names, log


def passed_tests(log, count):
    """Count expected panics and distinguish identical names in separate binaries."""
    parts = re.split(r"^ +Running (tests/\S+\.rs) \([^\n]+\)$", log, flags=re.MULTILINE)
    if len(parts) != 1 + 2 * count or len(set(parts[1::2])) != count:
        return []
    result = []
    for source, body in zip(parts[1::2], parts[2::2], strict=True):
        totals = re.findall(
            r"^test result: ok\. (\d+) passed; 0 failed; (\d+) ignored;",
            body,
            re.MULTILINE,
        )
        names = re.findall(r"^test ([^\n]+?) \.\.\. ok$", body, re.MULTILINE)
        if (
            len(totals) != 1
            or not names
            or int(totals[0][0]) != len(names)
            or len(set(names)) != len(names)
        ):
            return []
        result.extend(f"{source}::{n}" for n in names)
    return sorted(result)


def caught(log, marker, path):
    """Require a failed test with a runtime panic at the generated helper."""
    filename = re.escape(Path(path).name)
    return bool(
        re.search(
            r"^thread '[^\n]+'[^\n]* panicked at [^\n]*/recalled/"
            + filename
            + r":\d+:\d+:\n"
            + re.escape(marker)
            + r"$",
            log,
            re.MULTILINE,
        )
    )
