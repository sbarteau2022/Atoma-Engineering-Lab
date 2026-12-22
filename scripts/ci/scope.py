#!/usr/bin/env python3
"""Name the crates a pull request's CI run tests: those it touches and their direct dependents.

    scope.py --base <commit>    scope of the diff <commit>..HEAD
    scope.py --full             every crate (the nightly run, and runs by hand)

Prints the scope and, when GITHUB_OUTPUT is set, writes it there:
  crates    JSON list of the crates to test
  touched   JSON list of the crates whose own files changed
  packages  the crates as `-p` arguments
  native    true when the C++ runtime (native/) or the parity runner changed
  full      true when nothing was left out

Owner's rules: tests are scoped to the implementation (2026-12-19), and the suite runs end to end over night, or
by hand when implementations do not integrate (2026-12-22). A crate further away than a direct dependent is
linted here (clippy covers the workspace) and tested by the nightly run. A path no rule below names selects
everything.

Provenance: written in this repository (2026-12-22).
"""
import argparse, json, os, pathlib, re, subprocess, sys, tomllib

ENGINE = "om-engine-sys"  # builds native/
# Files the CI's own always-on steps check, and that no crate compiles.
DOCS = re.compile(r"^(evidence|adjustment-log|scripts|sandbox|third_party)/|^[^/]+\.md$|^(LICENSE|\.gitignore|preregistrations\.freeze)$")
# The living documents: om-freeze and check_readme.py read them in every run, so naming one selects no crate.
LIVING = re.compile(r"^(adjustment-log/|[^/]+\.md$)")
PARITY = "sandbox/mlx-executor/parity/"


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout


def workspace(root):
    """{crate: (its directory, the workspace crates it names as dependencies of any kind)}"""
    manifests = {}
    for path in sorted((root / "crates").glob("*/Cargo.toml")):
        data = tomllib.loads(path.read_text())
        manifests[data["package"]["name"]] = (f"crates/{path.parent.name}/", data)
    if not manifests:
        sys.exit("scope.py: no crate under crates/")
    out = {}
    for name, (where, data) in manifests.items():
        tables = [data, *data.get("target", {}).values()]
        deps = set()
        for table in tables:
            for kind in ("dependencies", "dev-dependencies", "build-dependencies"):
                for key, spec in table.get(kind, {}).items():
                    deps.add(spec.get("package", key) if isinstance(spec, dict) else key)
        out[name] = (where, deps & manifests.keys())
    return out


def readers(root, crates, path):
    """Crates whose files name this path outside a line comment (a test that reads it)."""
    hits = subprocess.run(["git", "-C", str(root), "grep", "-nF", "-e", path, "--", "crates"],
                          capture_output=True, text=True)
    if hits.returncode not in (0, 1):
        sys.exit(f"scope.py: git grep failed: {hits.stderr}")
    names = set()
    for line in hits.stdout.splitlines():
        file, _, text = line.split(":", 2)
        if not text.lstrip().startswith(("//", "#")):
            names |= {c for c, (where, _) in crates.items() if file.startswith(where)}
    return names


def scope(root, changed):
    crates = workspace(root)
    touched, read, native, why = set(), set(), False, None
    for path in changed:
        owner = next((c for c, (where, _) in crates.items() if path.startswith(where)), None)
        if owner:
            touched.add(owner)
        elif path.startswith("native/"):
            touched.add(ENGINE)
            native = True
        elif path.startswith("scripts/ci/"):
            why = why or path
        elif DOCS.match(path):
            native |= path.startswith(PARITY)
            if not LIVING.match(path):
                read |= readers(root, crates, path)
        else:  # the lock, the workspace manifest, the workflows, a deleted crate, anything new
            why = why or path
    if why:
        return everything(root) | {"why": why}
    dependents = {c for c, (_, deps) in crates.items() if deps & touched}
    return {"crates": sorted(touched | read | dependents), "touched": sorted(touched), "native": native, "full": False,
            "why": f"{len(changed)} files"}


def everything(root):
    names = sorted(workspace(root))
    return {"crates": names, "touched": names, "native": True, "full": True, "why": "asked"}


def main():
    ap = argparse.ArgumentParser()
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--base")
    which.add_argument("--full", action="store_true")
    ap.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[2])
    args = ap.parse_args()
    if args.full:
        s = everything(args.root)
    else:
        diff = git(args.root, "diff", "--name-only", "--no-renames", "-z", args.base, "HEAD")
        s = scope(args.root, [p for p in diff.split("\0") if p])
    out = {
        "crates": json.dumps(s["crates"]),
        "touched": json.dumps(s["touched"]),
        "packages": " ".join(f"-p {c}" for c in s["crates"]),
        "native": str(s["native"]).lower(),
        "full": str(s["full"]).lower(),
    }
    print(f"scope: {'everything' if s['full'] else 'scoped'} ({s['why']})")
    for key, value in out.items():
        print(f"  {key}={value}")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.writelines(f"{k}={v}\n" for k, v in out.items())


if __name__ == "__main__":
    main()
