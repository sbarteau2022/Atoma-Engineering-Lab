#!/usr/bin/env python3
"""Name the crates a pull request's CI run tests: those it touches and their direct dependents.

    scope.py --base <commit>    scope of the diff <commit>..HEAD
    scope.py --full             every crate (the nightly run, and runs by hand)

Prints the scope and, when GITHUB_OUTPUT is set, writes it there:
  crates    JSON list of the crates to test
  touched   JSON list of the crates whose own files changed
  packages  the crates as `-p` arguments
  native    true when the C++ runtime (native/) or the parity runner changed
  native_suites  true when something the C++ engine's own suites read changed (NATIVE_INPUTS below)
  mlx_packages, mlx_features  the scoped crates that have an `mlx` feature, as `-p` arguments and a feature list
  spec_s1_mutants  true when a file the mutants of the SPEC-S1 reader are made from changed (MUTANT_INPUTS below)
  full      true when nothing was left out

Owner's rules: tests are scoped to the implementation (2026-12-19), and the suite runs end to end over night, or
by hand when implementations do not integrate (2026-12-22). A crate further away than a direct dependent is
linted here (clippy covers the workspace) and tested by the nightly run. A path no rule below names selects
everything.

Cargo.lock (owner, 2026-12-23, "om-ir ... is the multi hour ci issue"): a lock change used to select everything, and
3 of 10 pull request runs on 2026-12-23 were full for that alone. Now the lock is read at both ends: a package whose
entry changed (added, removed, new version, source, checksum or dependency list) touches every workspace crate that
reaches it through the lock's dependency lists, at either end. Names are matched without versions, which can only
select more. A lock that does not parse, or a change outside its package list, still selects everything. A patched
package under third_party/ counts as a changed package of that name.

The workspace manifest (2026-12-24, ONE_MIND §3.3.1): the root Cargo.toml used to select everything, so every pull
request that added a crate ran every test at every push. Now it is read at both ends: when the two differ only in
members added to the workspace, the new members are touched; a change of text that changes no value touches no
crate. Either way the crates that read a Cargo.toml are selected, as for any file a crate reads (below): tests read
the root manifest and each member's as text (om-drive's check that no manifest turns its test seam on, om-code's
own manifest reader over this repository), and a new member is a manifest they have not seen. A member removed, any
other difference (a profile, a lint, the resolver, `exclude`; values are compared with their types, so `debug = 1`
is not `debug = true`), a member that is no crate under crates/, or a manifest that is not a table of values at
either end still selects everything.

Files crates read (audit, 2026-12-23): a changed file selects every crate that names it, or that joins paths onto a
directory holding it, whatever part of the tree it is in. A binary file that holds such a name counts too (2026-12-24:
the scope job stopped on git's "Binary file … matches" line for any path a binary file names; the stores of a recorded
run under crates/om-harness name `crates/om-dag/src/` and `evidence/review/s2b-R15.txt`). Three readers are left to
the nightly run by choice:
om-code's parse of every tracked .rs file, the feature builds of om-harness-model when only a crate under it
changed, and the tests that walk crates/ and read every member's manifest (the two named above) when a crate's own
Cargo.toml changes and the root manifest does not.

The mutants of the SPEC-S1 reader (2026-12-24, ONE_MIND §3.3.1 Result 8): the gate ran them in every run, 53 to
85 s of its slowest job over the 17 harness pull request runs read. A mutant is one edit of the reader, judged by
the reader's test, so the three files named in MUTANT_INPUTS are all the step reads, apart from the PR-SPEC-S1 block
of ONE_MIND.md that the test quotes, whose bytes om-freeze holds in every run. The reader's test itself still runs
in every run; the mutants run when one of the three files changed, and in every full run.

Provenance: written in this repository (2026-12-22).
"""
import argparse, json, os, pathlib, re, subprocess, sys, tomllib

ENGINE = "om-engine-sys"  # builds native/
# Files the CI's own always-on steps check, and that no crate compiles.
DOCS = re.compile(r"^(evidence|adjustment-log|scripts|sandbox|third_party)/|^[^/]+\.md$|^(LICENSE|\.gitignore|preregistrations\.freeze)$")
# The living documents: om-freeze and check_readme.py read them in every run, so naming one selects no crate.
LIVING = re.compile(r"^(adjustment-log/|[^/]+\.md$)")
PARITY = "sandbox/mlx-executor/parity/"
MLX = ("om-engine-sys", "om-core", "om-drive", "om-server")  # the crates with an `mlx` feature
# What native/rt/tests/run_tests.sh and the steps around it read outside native/: a test opens cordic.rs, and
# mlx_cpu_root.sh takes the MLX version from the one line of mlx.rs named here.
NATIVE_INPUTS = ("scripts/fx/gen_fx_tables.py", "scripts/verify/mlx_cpu_root.sh", "crates/om-fixed/src/cordic.rs")
MLX_PIN = ("crates/om-server/src/mlx.rs", "pub const PROVEN_MLX_VERSION")
# What scripts/bench/tests/spec_s1_reader_mutants.sh reads: the reader it edits, the test that judges each edit, itself.
MUTANT_INPUTS = ("scripts/bench/spec_s1_read.py", "scripts/bench/tests/test_spec_s1_read.sh",
                 "scripts/bench/tests/spec_s1_reader_mutants.sh")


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


def grep_lines(text):
    """(path, line) of each hit `git grep -zn` printed: <path> NUL <line number> NUL <line> and a line feed (git's
    usage text promises the NUL after the path only, so a ':' after the line number is read too). A path may hold a
    line feed, so the text is not split at them: text that is not a hit stops the script here when no hit follows
    it, and is otherwise read as the start of the next hit's path, which grep_readers() refuses."""
    hits = list(re.finditer(r"([^\0]+)\0[0-9]+[\0:]([^\n]*)\n", text))
    if sum(m.end() - m.start() for m in hits) != len(text):
        sys.exit("scope.py: git grep printed something that is not <path> NUL <line number> NUL <line>")
    return [(m.group(1), m.group(2)) for m in hits]


def grep_readers(lines, listed, crates):
    """Crates that two answers of `git grep` over crates/ name as readers: `lines` is the hits in text files
    (-zn -I), `listed` the files that hold a name at all (-zl). A text file reads the path where a hit is outside
    a line comment. A file with no line among the hits is one git takes for binary (the store of a recorded run):
    it has no line to tell a comment from a use, so it counts as a reader, which can only select more."""
    hits, files = grep_lines(lines), [file for file in listed.split("\0") if file]
    for file in [file for file, _ in hits] + files:
        if not file.startswith("crates/"):  # the pathspec; anything git printed before a path is read as its start
            sys.exit(f"scope.py: git grep named {file!r}, which is not under crates/")

    def owners(file):
        return {c for c, (where, _) in crates.items() if file.startswith(where)}

    found, texts = set(), set()
    for file, text in hits:
        texts.add(file)
        text = text.lstrip()
        if not text.startswith("//") and (not text.startswith("#") or text.startswith("#[")):
            found |= owners(file)
    for file in files:
        if file not in texts:
            found |= owners(file)
    return found


def readers(root, crates, path):
    """Crates whose files name this path outside a line comment (a test that reads it): the path itself, or a
    directory above it where the string ends or goes on with a placeholder, with or without its first component."""
    parts = path.split("/")
    names = [path]
    if parts[0] in ("crates", "evidence") and len(parts) > 2:
        names.append("/".join(parts[1:]))  # "../../<crate>/…", or a join onto the evidence folder
    for n in range(2, len(parts)):
        folder = "/".join(parts[:n])
        names += [f'{folder}"', f"{folder}/{{", f'{folder}/"']
        if parts[0] == "evidence" and n > 2:
            folder = "/".join(parts[1:n])
            names += [f'"{folder}"', f'"{folder}/{{', f'"{folder}/"']

    def grep(*flags):
        # -z: a NUL ends each path, so a path or a line may hold any other byte. Bytes that are not UTF-8 are kept
        # as Python keeps them in a file name, so two paths that differ stay two and match the map's folders.
        # --no-color, --no-column: a color.grep, color.ui or grep.column setting in any git config would change
        # what is printed around a path.
        r = subprocess.run(["git", "-C", str(root), "grep", "--no-color", "--no-column", "-zF", *flags,
                            *(a for n in names for a in ("-e", n)), "--", "crates"], capture_output=True)
        if r.returncode not in (0, 1):
            sys.exit(f"scope.py: git grep failed: {r.stderr.decode(errors='replace')}")
        return r.stdout.decode(errors="surrogateescape")

    return grep_readers(grep("-nI"), grep("-l"), crates)


def lock_packages(text):
    """{name: [entries]} of a Cargo.lock; None when it does not parse or names no package."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return None
    entries = data.get("package")
    if not isinstance(entries, list) or not entries:
        return None
    out = {}
    for e in entries:
        out.setdefault(e["name"], []).append(e)
    return {"rest": {k: v for k, v in data.items() if k != "package"}, "packages": out}


def lock_touched(root, base, members, patched=frozenset()):
    """Workspace crates whose locked dependency closure changed between `base` and the working tree's HEAD, the
    packages in `patched` counted as changed.

    None means "cannot tell": the caller then selects everything."""
    def read(rev):
        r = subprocess.run(["git", "-C", str(root), "show", f"{rev}:Cargo.lock"], capture_output=True, text=True)
        return lock_packages(r.stdout) if r.returncode == 0 else None
    old, new = read(base), read("HEAD")
    if old is None or new is None or old["rest"] != new["rest"]:
        return None
    key = lambda es: sorted(json.dumps(e, sort_keys=True) for e in es)
    names = old["packages"].keys() | new["packages"].keys()
    changed = {n for n in names if key(old["packages"].get(n, [])) != key(new["packages"].get(n, []))} | patched
    touched = set()
    for lock in (old, new):
        deps = {n: {d.split(" ")[0] for e in es for d in e.get("dependencies", [])} for n, es in lock["packages"].items()}
        for member in members & lock["packages"].keys():
            seen, todo = set(), [member]
            while todo:
                n = todo.pop()
                if n not in seen:
                    seen.add(n)
                    todo.extend(deps.get(n, ()))
            if seen & changed:
                touched.add(member)
    return touched


def manifest_added(root, base, crates):
    """Workspace crates the root Cargo.toml adds as members between `base` and HEAD, when that is all it changes.

    None means "cannot tell" or "something else changed": the caller then selects everything."""
    def read(rev):
        r = subprocess.run(["git", "-C", str(root), "show", f"{rev}:Cargo.toml"], capture_output=True)
        try:
            data = tomllib.loads(r.stdout.decode()) if r.returncode == 0 else None
        except (tomllib.TOMLDecodeError, UnicodeDecodeError):
            return None
        table = data.get("workspace") if isinstance(data, dict) else None
        members = table.get("members") if isinstance(table, dict) else None
        if not isinstance(members, list) or not all(isinstance(m, str) for m in members):
            return None
        rest = {**data, "workspace": {k: v for k, v in table.items() if k != "members"}}
        # As text, so that a value keeps its type: to Python 1 == True, and to cargo `debug = 1` is not `debug = true`.
        return set(members), json.dumps(rest, sort_keys=True, default=repr)
    old, new = read(base), read("HEAD")
    if old is None or new is None or old[1] != new[1] or old[0] - new[0]:
        return None
    by_folder = {where: name for name, (where, _) in crates.items()}
    added = {by_folder.get(member.rstrip("/") + "/") for member in new[0] - old[0]}
    return None if None in added else added


def pinned(root, rev):
    """The line of MLX_PIN at a commit."""
    r = subprocess.run(["git", "-C", str(root), "show", f"{rev}:{MLX_PIN[0]}"], capture_output=True, text=True)
    return [line for line in r.stdout.splitlines() if line.startswith(MLX_PIN[1])]


def package_of(root, path):
    """The package a third_party/ file belongs to; None when its manifest is gone."""
    try:
        return tomllib.loads((root / "/".join(path.split("/")[:2]) / "Cargo.toml").read_text())["package"]["name"]
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        return None


def scope(root, changed, base=None):
    crates = workspace(root)
    touched, read, patched, native, suites, lock, manifest, why = set(), set(), set(), False, False, False, False, None
    mutants = any(path in MUTANT_INPUTS for path in changed)
    for path in changed:
        owner = next((c for c, (where, _) in crates.items() if path.startswith(where)), None)
        suites |= path.startswith("native/") or path in NATIVE_INPUTS
        suites |= path == MLX_PIN[0] and (base is None or pinned(root, base) != pinned(root, "HEAD"))
        if owner:
            touched.add(owner)
            read |= readers(root, crates, path)
        elif path.startswith("native/"):
            touched.add(ENGINE)
            read |= readers(root, crates, path)
            native = True
        elif path == "Cargo.lock":
            lock = True
        elif path == "Cargo.toml":
            manifest = True
            read |= readers(root, crates, path)
        elif path.startswith("scripts/ci/"):
            why = why or path
        elif path.startswith("third_party/") and path.count("/") > 1:
            package = package_of(root, path)
            patched |= {package}
            why = why or (path if package is None else None)
        elif DOCS.match(path):
            native |= path.startswith(PARITY)
            if not LIVING.match(path):
                read |= readers(root, crates, path)
        else:  # the workflows, a deleted crate, anything new
            why = why or path
    if manifest and not why:
        added = manifest_added(root, base, crates) if base is not None else None
        if added is None:
            why = "Cargo.toml"
        else:
            touched |= added
    if (lock or patched) and not why:
        locked = lock_touched(root, base, crates.keys(), frozenset(patched)) if base is not None else None
        if locked is None:
            why = "Cargo.lock"
        else:
            touched |= locked
    if why:
        return everything(root) | {"why": why}
    dependents = {c for c, (_, deps) in crates.items() if deps & touched}
    return {"crates": sorted(touched | read | dependents), "touched": sorted(touched), "native": native,
            "native_suites": suites, "mutants": mutants, "full": False, "why": f"{len(changed)} files"}


def everything(root):
    names = sorted(workspace(root))
    return {"crates": names, "touched": names, "native": True, "native_suites": True, "mutants": True, "full": True,
            "why": "asked"}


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
        s = scope(args.root, [p for p in diff.split("\0") if p], args.base)
    mlx = [c for c in MLX if c in s["crates"]]
    out = {
        "crates": json.dumps(s["crates"]),
        "touched": json.dumps(s["touched"]),
        "packages": " ".join(f"-p {c}" for c in s["crates"]),
        "native": str(s["native"]).lower(),
        "native_suites": str(s["native_suites"]).lower(),
        "mlx_packages": " ".join(f"-p {c}" for c in mlx),
        "mlx_features": ",".join(f"{c}/mlx" for c in mlx),
        "spec_s1_mutants": str(s["mutants"]).lower(),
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
