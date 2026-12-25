#!/usr/bin/env python3
"""Name the crates a pull request's CI run tests: those it touches and their direct dependents.

    scope.py --base <commit>             scope of the diff <commit>..HEAD
    scope.py --base <commit> --tested    the same, when a green run has tested this very change (tested.py): of its
                                         jobs, those alone whose saved cache the change makes useless
    scope.py --full                      every crate (the nightly run, and runs by hand)

Prints the scope and, when GITHUB_OUTPUT is set, writes it there:
  crates    JSON list of the crates to test
  touched   JSON list of the crates whose own files changed
  packages  the crates as `-p` arguments
  native    true when the C++ runtime (native/) or the parity runner changed
  native_suites  true when something the C++ engine's own suites read changed (NATIVE_INPUTS below)
  mlx_packages, mlx_features  the scoped crates that have an `mlx` feature, as `-p` arguments and a feature list
  parity    true when the parity runner, or a crate it is built from, changed
  spec_s1_mutants  true when a file the mutants of the SPEC-S1 reader are made from changed (MUTANT_INPUTS below)
  jobs      JSON list of the jobs of gate.yml that run (JOBS below); each job's `if` looks itself up here
  whole     JSON list of the jobs whose own steps changed: their steps run whatever the crates in scope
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
in every run; the mutants run when one of the three files changed, when their step or one above it in its job did (the
workflow, below), and in every full run.

The workflow (2026-12-24, ONE_MIND §3.3.1 Result 11): an edit of gate.yml used to select everything, and that was 52%
of the minutes of 32 hours of runs, most of it for one step added to the gate job. Now gate.yml is read at both
ends, job by job and step by step. A job whose text changed runs, with every step it has, as do the jobs it needs
and the jobs that need it; a job whose text did not change runs for the crates in scope, as before. A step can only
be moved by what comes before it, and three jobs are read that closely. In the gate job and in the scripts job, which
run in every run, the steps that ask for a scope run when one of them stands at the first change or below it, and in
the gate job the tests of every crate run when that step or anything above it changed. In the scope job what stands
below the step that runs this file (the crate map) moves no other job. A file under scripts/ci/ counts as a change of
the steps that name it or a script there that names it, its own test included: the tests are the last step of the
scripts job, so a script that no other step runs brings no crate, no other job and no mutants. What reaches every
job still selects everything: the lines above `jobs:`, the scope job down to that step, a script no step names or that
a script elsewhere names, a job that has no rule, a layout this file cannot read. A file of bindings/ (types written
out by a crate's test) or of apps/ (a page a crate's test works) touches the crates that read it; it too used to
select everything.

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
WORKFLOW = ".github/workflows/gate.yml"
SCOPE_JOB, SCOPE_STEP = "scope", "        id: scope"  # the job and the step that run this file
GATE_TESTS = "cargo test $PACKAGES"  # the gate job's step that tests the crates in scope
CACHE_STEP = "Swatinem/rust-cache@"
EVERY = ("gate", "scripts")  # the jobs of every run: a change of one runs its steps that ask for a scope only if it can move them
# When each job of the workflow runs: s is what scope() found. A job whose own text changed runs besides.
JOBS = {
    "gate": lambda s: True,
    "scripts": lambda s: True,  # the checks that need no Rust, beside the gate job (ONE_MIND §3.3.1, Result 15)
    "native": lambda s: s["native_suites"],
    "memory": lambda s: s["crates"] & {"om-memory"} or s["touched"] & {"om-harness-model"},
    # Two legs of the system gate are tests of om-server's release build, which is what ships: the recorded load, and
    # the 30 s a body is given, which no other job waits out. The other legs are tests of om-harness-model that the gate
    # job runs too. So a change of om-harness-model or om-seal alone does not bring this job: om-server is built from
    # neither (ONE_MIND §3.3.1, Results 13 and 14).
    "system": lambda s: s["touched"] & {"om-server", "om-sched", "om-drive"},
    "mind": lambda s: s["crates"] & {"om-mind", "om-hosted"} or s["touched"] & {"om-harness-model"},
    "code-c-family": lambda s: s["crates"] & {"om-code"} or s["touched"] & {"om-harness-model"},
    "mlx-cpu": lambda s: s["native"] or s["crates"] & set(MLX),
    "metal-text": lambda s: s["native"],
    "metal-compile": lambda s: s["native"],
}


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout


def named(manifest):
    """The packages a manifest names as dependencies of any kind, each under its own name."""
    for table in (manifest, *manifest.get("target", {}).values()):
        for kind in ("dependencies", "dev-dependencies", "build-dependencies"):
            for key, spec in table.get(kind, {}).items():
                yield spec.get("package", key) if isinstance(spec, dict) else key


def workspace(root):
    """{crate: (its directory, the workspace crates it names as dependencies of any kind)}"""
    manifests = {}
    for path in sorted((root / "crates").glob("*/Cargo.toml")):
        data = tomllib.loads(path.read_text())
        manifests[data["package"]["name"]] = (f"crates/{path.parent.name}/", data)
    if not manifests:
        sys.exit("scope.py: no crate under crates/")
    return {name: (where, set(named(data)) & manifests.keys()) for name, (where, data) in manifests.items()}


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


def names_of(path):
    """What a file under crates/ would hold to read this path: the path itself, or a directory above it where the string
    ends or goes on with a placeholder, with or without its first component."""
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
    return names


def readers(root, crates, paths):
    """Crates whose files name one of these paths outside a line comment (a test that reads it). One search for all the
    paths: a search each took 0.14 s a path (evidence/ci/tests-once-2026-12-25.txt)."""
    names = "\n".join(sorted({name for path in paths for name in names_of(path)}))
    if not names:
        return set()

    def grep(*flags):
        # -z: a NUL ends each path, so a path or a line may hold any other byte. Bytes that are not UTF-8 are kept
        # as Python keeps them in a file name, so two paths that differ stay two and match the map's folders.
        # --no-color, --no-column: a color.grep, color.ui or grep.column setting in any git config would change
        # what is printed around a path. -f -: one name a line; a path that holds a line feed is two names, as it is
        # to -e, which can only select more.
        r = subprocess.run(["git", "-C", str(root), "grep", "--no-color", "--no-column", "-zF", *flags, "-f", "-", "--",
                            "crates"], input=names.encode(errors="surrogateescape"), capture_output=True)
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


def show(root, rev, path):
    """A file at a commit; None when it is not there."""
    r = subprocess.run(["git", "-C", str(root), "show", f"{rev}:{path}"], capture_output=True)
    return r.stdout.decode(errors="surrogateescape") if r.returncode == 0 else None


def workflow_jobs(text):
    """{job: [its lines above `steps:`, its first step, its second, ...]} of the workflow, under "" the lines above
    `jobs:`. None when the text is not laid out as gate.yml is: `jobs:` last, a job at two spaces, its keys at four
    with `steps:` last, a step at six. Comment lines up to six spaces in are left out: no script of a step stands
    there."""
    out, job, steps, started = {"": [[]]}, "", False, False
    for line in (text or "").split("\n"):
        body = line.lstrip(" ")
        depth = len(line) - len(body)
        if body.startswith("#") and depth <= 6:
            continue
        if not started:
            started = line == "jobs:"
        elif body and depth < 4:
            name = re.fullmatch(r"  ([A-Za-z0-9_-]+):", line)
            if not name or name[1] in out:
                return None
            job, steps = name[1], False
            out[job] = [[]]
            continue
        elif body and not job:
            return None
        elif line == "    steps:" and not steps:
            steps = True
            continue
        elif body and steps:
            if line.startswith("      - "):
                out[job].append([])
            elif depth < 8 or len(out[job]) == 1:
                return None
        out[job][-1].append(line)
    if len(out) == 1:
        return None
    return {name: ["\n".join(part).rstrip() for part in parts] for name, parts in out.items()}


def place(parts, text):
    """Where the first part that holds this text stands; None when none does."""
    return next((n for n, part in enumerate(parts) if text in part), None)


def with_users(root, script):
    """A file under scripts/ci/ and the scripts there that name it, its test among them, and theirs; None when a script
    elsewhere names one."""
    found, todo = set(), [script]
    while todo:
        path = todo.pop()
        if path in found:
            continue
        found.add(path)
        r = subprocess.run(["git", "-C", str(root), "grep", "--no-color", "-lzF", "-e", path.split("/")[-1], "--",
                            "scripts", "native"], capture_output=True)
        if r.returncode not in (0, 1):
            sys.exit(f"scope.py: git grep failed: {r.stderr.decode(errors='replace')}")
        users = set(r.stdout.decode(errors="surrogateescape").split("\0")) - {""}
        if any(not user.startswith("scripts/ci/") for user in users):
            return None
        todo.extend(users)
    return found


def changed_jobs(root, base, scripts):
    """{job: the place of its first changed part} between `base` and HEAD: 0 is what stands above the job's steps, 1 its
    first step. `scripts` are the changed files under scripts/ci/. A job tied to a changed one by `needs`, either way,
    changes from its start: it takes or gives an artifact. The lines above `jobs:` are here under "", a job that has no
    rule in JOBS. None means the change can reach every job."""
    old, new = (workflow_jobs(show(root, rev, WORKFLOW)) for rev in (base, "HEAD"))
    if old is None or new is None:
        return None
    was, now = (jobs.get(SCOPE_JOB, []) for jobs in (old, new))
    decided = place(now, SCOPE_STEP)
    if decided is None or was[:decided + 1] != now[:decided + 1]:
        return None
    first = {}
    for job, parts in new.items():
        was = old.get(job, [])
        if parts != was and job != SCOPE_JOB:
            first[job] = next((n for n, pair in enumerate(zip(parts, was)) if pair[0] != pair[1]), min(len(parts), len(was)))
    for script in scripts:
        group = with_users(root, script)
        if group is None:
            return None
        places = [(job, place(parts, path)) for job, parts in new.items() for path in group]
        named = [(job, n) for job, n in places if n is not None]
        if not named or any(job == SCOPE_JOB and n <= decided for job, n in named):
            return None
        for job, n in named:
            if job != SCOPE_JOB:
                first[job] = min(n, first.get(job, n))
    needs = {job: set(re.findall(r"[A-Za-z0-9_-]+", "".join(re.findall(r"^    needs:(.*(?:\n      .*)*)", parts[0], re.M))))
             - {SCOPE_JOB} for job, parts in new.items()}
    todo = list(first)
    while todo:
        job = todo.pop()
        for other in new.keys() - first.keys():
            if other in needs[job] or job in needs[other]:
                first[other] = 0
                todo.append(other)
    return first


def moved(root, job, first):
    """What a change of a job from its part `first` on can move: (the step that tests the crates, a step that asks for a
    scope)."""
    parts = workflow_jobs(show(root, "HEAD", WORKFLOW))[job]
    tests = place(parts, GATE_TESTS)
    return tests is None or first <= tests, any("needs.scope." in part for part in parts[max(first, 1):])


def built_outside(root, rev):
    """What the jobs' caches hold is made from this: the packages of the lock that come from elsewhere, every way a
    manifest of the workspace asks for a package or a feature, the patched packages, the compiler's settings. Not in
    it: that one crate of the workspace now depends on another. No cache holds a crate of the workspace. What it brings
    from crates.io can be new to a job, which then builds that until main next saves its cache: minutes, not a check."""
    lock = lock_packages(show(root, rev, "Cargo.lock") or "")
    if lock is None:
        return None
    text = lambda value: json.dumps(value, sort_keys=True, default=repr)
    found = {text(e) for entries in lock["packages"].values() for e in entries if "source" in e}
    names = git(root, "ls-tree", "-r", "--name-only", "-z", rev, "--", "Cargo.toml", "crates").split("\0")
    for path in [n for n in names if re.fullmatch(r"(crates/[^/]+/)?Cargo\.toml", n)]:
        try:
            data = tomllib.loads(show(root, rev, path))
        except tomllib.TOMLDecodeError:
            return None
        shared, local = data.pop("workspace", {}), set()
        for table in [data, shared, *data.get("target", {}).values()]:
            for kind in ("dependencies", "dev-dependencies", "build-dependencies"):
                for key, spec in table.get(kind, {}).items():
                    if isinstance(spec, dict) and spec.get("path", "").startswith("../om-"):  # a crate of the workspace
                        local.add(f"dep:{key}")
                        spec = {k: v for k, v in spec.items() if k not in ("path", "optional")}
                    if spec:
                        found.add(text([key, spec]))
        asked = {key: [v for v in value if v not in local] for key, value in data.get("features", {}).items()}
        found |= {text([key, value]) for key, value in asked.items() if value}
        found |= {text([key, data[key]]) for key in ("profile", "patch") if key in data}
    trees = git(root, "ls-tree", rev, "--", "third_party", ".cargo", "rust-toolchain", "rust-toolchain.toml")
    return found | {trees}


def caches_to_renew(root, base):
    """Jobs whose cache on main is of little use after this change, so main's own run makes the next one. A job's key
    is made of its `env`, its runner and the steps down to the cache's; the patched packages and the compiler's settings
    are in built_outside(). To be wrong here costs minutes (the next runs build more, until the nightly run
    saves), never a check."""
    old, new = (workflow_jobs(show(root, rev, WORKFLOW)) for rev in (base, "HEAD"))
    if new is None:
        return set(JOBS)

    def key(jobs, job):
        parts = (jobs or {}).get(job)
        at = place(parts or [], CACHE_STEP)
        if at is None:
            return None
        env = re.findall(r"^env:(?:\n .*)*", jobs[""][0], re.M)
        return env, re.findall(r"^    (?:env|runs-on):.*(?:\n      .*)*", parts[0], re.M), parts[1:at + 1]
    cached = {job for job in new if key(new, job)}
    before = built_outside(root, base)
    if before is None or before != built_outside(root, "HEAD"):
        return cached
    return {job for job in cached if key(old, job) != key(new, job)}


def parity_crates(root, crates):
    """The workspace crates the parity runner (a workspace of its own, with a crate below it) is built from."""
    todo = [name for path in (root / PARITY).glob("**/Cargo.toml") for name in named(tomllib.loads(path.read_text()))]
    found = set()
    while todo:
        name = todo.pop()
        if name in crates and name not in found:
            found.add(name)
            todo.extend(crates[name][1])
    return found


def scope(root, changed, base=None):
    crates = workspace(root)
    touched, read, patched, native, suites, lock, manifest, why = set(), [], set(), False, False, False, False, None
    mutants = any(path in MUTANT_INPUTS for path in changed)
    scripts, edited = [], {}
    for path in changed:
        owner = next((c for c, (where, _) in crates.items() if path.startswith(where)), None)
        suites |= path.startswith("native/") or path in NATIVE_INPUTS
        suites |= path == MLX_PIN[0] and (base is None or pinned(root, base) != pinned(root, "HEAD"))
        if owner:
            touched.add(owner)
            read.append(path)
        elif path.startswith("native/"):
            touched.add(ENGINE)
            read.append(path)
            native = True
        elif path == "Cargo.lock":
            lock = True
        elif path == "Cargo.toml":
            manifest = True
            read.append(path)
        elif path == WORKFLOW or path.startswith("scripts/ci/"):
            scripts += [path] if path != WORKFLOW else []
            read.append(path)
            edited = None
        elif path.startswith("third_party/") and path.count("/") > 1:
            package = package_of(root, path)
            patched |= {package}
            why = why or (path if package is None else None)
        elif path.startswith(("bindings/", "apps/")):
            users = readers(root, crates, [path])
            touched |= users
            why = why or (None if users else path)
        elif DOCS.match(path):
            native |= path.startswith(PARITY)
            if not LIVING.match(path):
                read.append(path)
        else:  # another workflow, a deleted crate, anything new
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
    if edited is None and not why:
        edited = changed_jobs(root, base, scripts) if base is not None else None
        if edited is None or edited.keys() - JOBS.keys():
            why = scripts[0] if scripts else WORKFLOW
    if why:
        return everything(root) | {"why": why}
    dependents = {c for c, (_, deps) in crates.items() if deps & touched}
    found = {"crates": touched | readers(root, crates, read) | dependents, "touched": touched, "native": native, "native_suites": suites}
    jobs = [job for job, runs in JOBS.items() if runs(found) or job in edited]
    whole = {job for job, first in edited.items() if job not in EVERY or moved(root, job, first)[1]}
    tested = crates.keys() if "gate" in edited and moved(root, "gate", edited["gate"])[0] else found["crates"]
    mlx = MLX if "mlx-cpu" in whole else found["crates"]
    about = f"{len(changed)} files" + (f"; changed jobs: {', '.join(sorted(edited))}" if edited else "")
    return {"crates": sorted(found["crates"]), "touched": sorted(touched), "packages": sorted(tested), "native": native,
            "native_suites": suites, "mlx": [c for c in MLX if c in mlx], "mutants": mutants, "jobs": jobs,
            "parity": native or "mlx-cpu" in whole or bool(touched & parity_crates(root, crates)),
            "whole": sorted(whole), "full": False, "why": about}


def everything(root):
    names = sorted(workspace(root))
    return {"crates": names, "touched": names, "packages": names, "native": True, "native_suites": True,
            "mlx": [c for c in MLX if c in names], "mutants": True, "parity": True, "jobs": list(JOBS), "whole": [],
            "full": True, "why": "asked"}


def main():
    ap = argparse.ArgumentParser()
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--base")
    which.add_argument("--full", action="store_true")
    ap.add_argument("--tested", action="store_true")
    ap.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[2])
    args = ap.parse_args()
    if args.full and args.tested:
        ap.error("--tested goes with --base")
    if args.full:
        s = everything(args.root)
    else:
        diff = git(args.root, "diff", "--name-only", "--no-renames", "-z", args.base, "HEAD")
        s = scope(args.root, [p for p in diff.split("\0") if p], args.base)
    if args.tested:
        renew = caches_to_renew(args.root, args.base)
        s["jobs"] = [job for job in s["jobs"] if job in renew]
        s["why"] += "; tested before, so only the jobs whose cache is to be made again"
    out = {
        "crates": json.dumps(s["crates"]),
        "touched": json.dumps(s["touched"]),
        "packages": " ".join(f"-p {c}" for c in s["packages"]),
        "native": str(s["native"]).lower(),
        "native_suites": str(s["native_suites"]).lower(),
        "mlx_packages": " ".join(f"-p {c}" for c in s["mlx"]),
        "mlx_features": ",".join(f"{c}/mlx" for c in s["mlx"]),
        "parity": str(s["parity"]).lower(),
        "spec_s1_mutants": str(s["mutants"]).lower(),
        "jobs": json.dumps(s["jobs"]),
        "whole": json.dumps(s["whole"]),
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
