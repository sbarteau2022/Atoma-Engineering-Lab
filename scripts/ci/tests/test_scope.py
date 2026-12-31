#!/usr/bin/env python3
"""Checks of scripts/ci/scope.py on scratch repositories, and of its crate map on this one.

Provenance: written in this repository (2026-12-22). Consumer: the CI gate (.github/workflows/gate.yml).
Usage: python3 -I -B scripts/ci/tests/test_scope.py
"""
import json, os, pathlib, re, subprocess, sys, tempfile, textwrap, tomllib, unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/ci/scope.py"

# om-ir <- om-engine-sys <- om-core <- om-server; om-mind stands alone; om-bench needs om-core for tests only.
CRATES = {
    "om-ir": "",
    "om-engine-sys": '[dependencies]\nom-ir = { path = "../om-ir" }\n',
    "om-core": '[target."cfg(unix)".dependencies]\nengine = { package = "om-engine-sys", path = "../om-engine-sys" }\n',
    "om-server": '[dependencies]\nom-core = { path = "../om-core" }\nserde = "1"\n',
    "om-mind": "",
    "om-bench": '[dev-dependencies]\nom-core = { path = "../om-core" }\n',
}


class Scratch(unittest.TestCase):
    """A scratch repository, and the script run on it."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)
        self.git("init", "-q")
        for name, deps in CRATES.items():
            self.put(f"crates/{name}/Cargo.toml", f'[package]\nname = "{name}"\n{deps}')
            self.put(f"crates/{name}/src/lib.rs", "")
        self.put("crates/om-mind/tests/t.rs", '// evidence/quoted.txt\nlet p = "../../evidence/read.txt";\n')
        for path in ("Cargo.lock", "ONE_MIND.md", "native/rt/a.cpp", "evidence/read.txt", "evidence/quoted.txt",
                     "sandbox/mlx-executor/parity/src/main.rs"):
            self.put(path, "")
        self.commit()

    def git(self, *args):
        env = os.environ | {"GIT_CONFIG_GLOBAL": "/dev/null", "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
                            "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
        subprocess.run(["git", "-C", str(self.root), *args], check=True, capture_output=True, env=env)

    def put(self, path, text):
        file = self.root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)

    def commit(self):
        self.git("add", "-A")
        self.git("commit", "-qm", "c")

    def run_script(self, *args):
        out = self.root.parent / (self.root.name + ".out")
        out.write_text("")
        self.addCleanup(lambda: out.unlink(missing_ok=True))
        r = subprocess.run([sys.executable, "-I", "-B", str(SCRIPT), "--root", str(self.root), *args],
                           capture_output=True, text=True, env=os.environ | {"GITHUB_OUTPUT": str(out)})
        return r, dict(line.split("=", 1) for line in out.read_text().splitlines())

    def scope(self, *paths):
        for path in paths:
            self.put(path, (self.root / path).read_text() + "\n" if (self.root / path).exists() else "x\n")
        self.commit()
        r, out = self.run_script("--base", "HEAD^1")
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(out["crates"]), out


class Scope(Scratch):
    def test_a_crate_brings_its_direct_dependents_only(self):
        crates, out = self.scope("crates/om-ir/src/lib.rs")
        self.assertEqual(crates, ["om-engine-sys", "om-ir"])
        self.assertEqual(json.loads(out["touched"]), ["om-ir"])
        self.assertEqual(out["packages"], "-p om-engine-sys -p om-ir")
        self.assertEqual((out["native"], out["full"]), ("false", "false"))

    def test_test_only_dependents_count(self):
        self.assertEqual(self.scope("crates/om-core/src/lib.rs")[0], ["om-bench", "om-core", "om-server"])

    def test_the_cpp_runtime_is_the_engine_crate_and_a_renamed_target_dependency_counts(self):
        crates, out = self.scope("native/rt/a.cpp")
        self.assertEqual(crates, ["om-core", "om-engine-sys"])
        self.assertEqual(out["native"], "true")

    def test_documents_alone_test_no_crate(self):
        crates, out = self.scope("ONE_MIND.md", "evidence/new.txt", "evidence/quoted.txt")
        self.assertEqual((crates, out["packages"]), ([], ""))

    def test_a_file_a_test_reads_selects_that_crate(self):
        self.assertEqual(self.scope("evidence/read.txt")[0], ["om-mind"])

    def test_the_parity_runner_is_native(self):
        self.assertEqual(self.scope("sandbox/mlx-executor/parity/src/main.rs")[1]["native"], "true")

    def test_the_parity_runner_is_built_for_what_it_is_made_from_and_for_nothing_else(self):
        self.put("sandbox/mlx-executor/parity/Cargo.toml", '[dependencies]\nsha2 = "0.10"\n'
                 'om-engine-sys = { path = "../../../crates/om-engine-sys" }\n')
        self.put("crates/om-engine-sys/tests/t.rs", 'let p = "../../evidence/quoted.txt";\n')
        self.commit()
        for path, want in (("crates/om-engine-sys/src/lib.rs", "true"), ("crates/om-ir/src/lib.rs", "true"),
                           ("native/rt/a.cpp", "true"), ("sandbox/mlx-executor/parity/Cargo.toml", "true"),
                           ("crates/om-core/src/lib.rs", "false"), ("crates/om-server/src/lib.rs", "false"),
                           ("evidence/read.txt", "false"), ("evidence/quoted.txt", "false")):
            self.assertEqual(self.scope(path)[1]["parity"], want, path)
        self.assertEqual(self.run_script("--full")[1]["parity"], "true")

    def test_every_way_the_parity_runner_can_name_a_crate_counts(self):
        path = 'path = "../../../crates/om-engine-sys"'
        for manifest, below in ((f'[dependencies]\nengine = {{ package = "om-engine-sys", {path} }}\n', ""),
                                (f'[target."cfg(unix)".dependencies]\nom-engine-sys = {{ {path} }}\n', ""),
                                (f"[build-dependencies]\nom-engine-sys = {{ {path} }}\n", ""),
                                ('[dependencies]\nfiles = { path = "files" }\n', f"[dependencies]\nom-engine-sys = {{ {path} }}\n"),
                                ("", "")):
            self.put("sandbox/mlx-executor/parity/Cargo.toml", manifest)
            self.put("sandbox/mlx-executor/parity/files/Cargo.toml", below)
            self.commit()
            want = "true" if manifest else "false"
            self.assertEqual(self.scope("crates/om-engine-sys/src/lib.rs")[1]["parity"], want, manifest + below)

    def test_the_cpp_suites_run_for_what_they_read_and_for_nothing_else(self):
        self.put("crates/om-server/src/mlx.rs", 'pub const PROVEN_MLX_VERSION: &str = "1";\n')
        self.commit()
        for path, want in (("native/rt/a.cpp", "true"), ("scripts/fx/gen_fx_tables.py", "true"),
                           ("scripts/verify/mlx_cpu_root.sh", "true"), ("crates/om-ir/src/lib.rs", "false"),
                           ("ONE_MIND.md", "false"), ("crates/om-server/src/mlx.rs", "false")):
            self.assertEqual(self.scope(path)[1]["native_suites"], want, path)
        self.put("crates/om-server/src/mlx.rs", 'pub const PROVEN_MLX_VERSION: &str = "2";\n')
        self.commit()
        self.assertEqual(self.run_script("--base", "HEAD^1")[1]["native_suites"], "true")
        self.assertEqual(self.run_script("--full")[1]["native_suites"], "true")

    def test_the_mlx_job_gets_only_the_mlx_crates_in_scope(self):
        _, out = self.scope("crates/om-server/src/lib.rs")
        self.assertEqual((out["mlx_packages"], out["mlx_features"]), ("-p om-server", "om-server/mlx"))
        _, out = self.scope("crates/om-mind/src/lib.rs")
        self.assertEqual((out["mlx_packages"], out["mlx_features"]), ("", ""))

    def test_readers_are_found_through_folders_native_files_and_other_crates(self):
        self.put("crates/om-mind/tests/dirs.rs", 'let a = root.join("../../evidence").join("m1/runs");\n'
                 'let b = "../../native/rt";\n#[path = "../../om-bench/tests/shared/mod.rs"]\nmod shared;\n'
                 '// "../../evidence/quiet/x"\n    // "../../evidence/indent/x"\n# "../../evidence/hash/x"\n')
        self.commit()
        for path, want in (("evidence/m1/runs/7/log.bin", True), ("evidence/quiet/x/y", False),
                           ("evidence/indent/x/y", False), ("evidence/hash/x/y", False),
                           ("native/rt/a.cpp", True), ("crates/om-bench/tests/shared/mod.rs", True),
                           ("crates/om-bench/src/lib.rs", False)):
            self.assertEqual("om-mind" in self.scope(path)[0], want, path)

    def test_the_one_search_for_all_the_changed_paths_finds_the_readers_of_each(self):
        self.put("crates/om-bench/tests/t.rs", 'let p = "../../evidence/second.txt";\n')
        self.put("crates/om-server/tests/t.rs", 'let p = "../../evidence/third.txt";\n')
        self.put("evidence/second.txt", "")
        self.put("evidence/third.txt", "")
        self.commit()
        # In the order Git lists them: one that nothing reads, three that a crate each reads, one that nothing reads.
        paths = ["README.md", "evidence/read.txt", "evidence/second.txt", "evidence/third.txt", "evidence/zero.txt"]
        self.assertEqual(self.scope(*paths)[0], ["om-bench", "om-mind", "om-server"])

    def test_a_reader_is_found_in_a_binary_file_and_in_a_line_that_is_not_plain_text(self):
        # The store of a recorded run names a folder: git prints "Binary file … matches" for it and no line.
        blob = self.root / "crates/om-mind/tests/fixtures/store/blob"
        blob.parent.mkdir(parents=True)
        blob.write_bytes(b'om-loop-reply\x03\x00\x00{"run":"ls crates/om-bench/src/"}\x00')
        # A text file whose line holds a form feed, a line separator and a byte that is not UTF-8 after the name.
        text = self.root / "crates/om-server/tests/odd.rs"
        text.parent.mkdir(parents=True)
        text.write_bytes(b'let p = "../../evidence/quoted.txt"; \x0c \xe2\x80\xa8 caf\xe9\n')
        # A reader whose own name holds a line feed: the path ends at a NUL, not at the end of a line.
        self.put("crates/om-core/tests/two\nlines.rs", 'let p = "evidence/quoted.txt";\n')
        self.commit()
        self.assertEqual(self.scope("crates/om-bench/src/lib.rs")[0], ["om-bench", "om-mind"])
        self.assertEqual(self.scope("evidence/quoted.txt")[0], ["om-core", "om-server"])
        self.assertEqual(self.scope("crates/om-bench/tests/t.rs")[0], ["om-bench"])  # the blob names src/ only

    def test_a_binary_reader_counts_beside_text_hits_and_beside_another_binary_reader(self):
        # Two stores in two crates hold the name; a comment next to one of them, a comment in a fourth crate and a
        # real use in a third hold it too. Neither a text hit nor the other store hides a store.
        for crate in ("om-mind", "om-core"):
            blob = self.root / f"crates/{crate}/tests/fixtures/store/blob"
            blob.parent.mkdir(parents=True)
            blob.write_bytes(b'\x00{"run":"ls crates/om-bench/src/"}')
        self.put("crates/om-mind/tests/fixtures/store/note.rs", '// "crates/om-bench/src/"\n')
        self.put("crates/om-server/tests/u.rs", 'let d = "crates/om-bench/src/";\n')
        self.put("crates/om-ir/tests/c.rs", '// "crates/om-bench/src/"\n')
        self.commit()
        self.assertEqual(self.scope("crates/om-bench/src/lib.rs")[0], ["om-bench", "om-core", "om-mind", "om-server"])

    def test_two_readers_whose_names_differ_only_in_bytes_that_are_not_text_stay_two(self):
        # A comment in one file and a store beside it: under a lossy reading of the names the comment hides the store.
        folder = os.fsencode(self.root / "crates/om-ir/tests")
        os.makedirs(folder)
        for name, body in ((b"f\xff", b'// "evidence/quoted.txt"\n'), (b"f\xfe", b'\x00{"read":"evidence/quoted.txt"}')):
            with open(folder + b"/" + name, "wb") as file:
                file.write(body)
        self.commit()
        self.assertEqual(self.scope("evidence/quoted.txt")[0], ["om-ir"])

    def test_a_git_grep_that_fails_stops_the_script(self):
        sys.path.insert(0, str(SCRIPT.parent))
        import scope
        with tempfile.TemporaryDirectory() as outside:  # no repository: git grep ends with 128
            with self.assertRaises(SystemExit):
                scope.readers(pathlib.Path(outside), {"om-mind": ("crates/om-mind/", set())}, "evidence/quoted.txt")

    def test_git_grep_output_that_is_not_hits_stops_the_script(self):
        sys.path.insert(0, str(SCRIPT.parent))
        import scope
        self.assertEqual(scope.grep_lines("a/b\nc.rs\x001\x00 x\x00y \na\x0012\x00\n"),
                         [("a/b\nc.rs", " x\x00y "), ("a", "")])
        self.assertEqual(scope.grep_lines(""), [])
        self.assertEqual(scope.grep_lines("a\x0012:x\n"), [("a", "x")])  # a git that ends the line number as grep does
        for text in ("Binary file crates/a/blob matches\n", "a\x001\x00x\nBinary file b matches\n", "a\x001\x00x",
                     "a:1:x\n", "a\x00one\x00x\n"):
            with self.assertRaises(SystemExit, msg=repr(text)):
                scope.grep_lines(text)
        # Text that is not a hit, before a hit or before a listed file, is read as the start of that path: the
        # reading stops on a path that is not under crates/.
        crates = {"om-mind": ("crates/om-mind/", set())}
        self.assertEqual(scope.grep_readers("crates/om-mind/t.rs\x001\x00// x\n", "crates/om-mind/t.rs\0", crates), set())
        self.assertEqual(scope.grep_readers("crates/om-mind/t.rs\x001\x00// x\n",
                                            "crates/om-mind/t.rs\0crates/om-mind/blob\0", crates), {"om-mind"})
        for lines, listed in (("Binary file b matches\ncrates/om-mind/t.rs\x001\x00x\n", "crates/om-mind/t.rs\0"),
                              ("", "warning: w\ncrates/om-mind/blob\0"),
                              ("", "\x1b[35mcrates/om-mind/blob\x1b[m\0")):
            with self.assertRaises(SystemExit, msg=repr((lines, listed))):
                scope.grep_readers(lines, listed, crates)

    def test_the_colour_and_column_settings_of_git_change_nothing(self):
        # om-mind names evidence/quoted.txt in a comment, evidence/read.txt in a use; om-core's store names the first.
        blob = self.root / "crates/om-core/tests/fixtures/store/blob"
        blob.parent.mkdir(parents=True)
        blob.write_bytes(b'\x00{"read":"evidence/quoted.txt"}')
        self.commit()
        for setting in (None, ("color.grep", "always"), ("color.ui", "always"), ("grep.column", "true")):
            if setting:
                self.git("config", *setting)
            self.assertEqual(self.scope("evidence/quoted.txt")[0], ["om-core"], setting)
            self.assertEqual(self.scope("evidence/read.txt")[0], ["om-mind"], setting)
            if setting:
                self.git("config", "--unset", setting[0])

    def test_a_patched_package_touches_the_crates_that_reach_it(self):
        self.put("Cargo.lock", self.LOCK)
        self.put("third_party/surrealdb-2.0.0/Cargo.toml", '[package]\nname = "surrealdb"\n')
        self.commit()
        self.assertEqual(self.scope("third_party/surrealdb-2.0.0/src/lib.rs")[0], ["om-mind"])

    def test_what_no_rule_names_selects_everything(self):
        for path in ("Cargo.lock", ".github/workflows/gate.yml", "scripts/ci/scope.py", "new-place/file"):
            crates, out = self.scope(path)
            self.assertEqual((crates, out["full"]), (sorted(CRATES), "true"), path)

    def test_a_binding_touches_the_crates_that_read_it_and_selects_everything_when_none_does(self):
        self.put("crates/om-core/src/lib.rs", 'const T: &str = include_str!("../../../bindings/Plan.ts");\n')
        self.commit()
        crates, out = self.scope("bindings/Plan.ts")
        self.assertEqual((json.loads(out["touched"]), crates, out["full"]), (["om-core"], ["om-bench", "om-core", "om-server"], "false"))
        self.assertEqual(self.scope("bindings/Plan.ts", "bindings/Unread.ts")[1]["full"], "true")

    def test_a_pages_source_touches_the_crate_that_works_the_page(self):
        self.put("crates/om-core/src/lib.rs", 'const T: &str = "../../apps/ares/";\n')
        self.commit()
        crates, out = self.scope("apps/ares/src/run.ts")
        self.assertEqual((json.loads(out["touched"]), crates, out["full"]), (["om-core"], ["om-bench", "om-core", "om-server"], "false"))
        self.assertEqual(self.scope("apps/other/main.ts")[1]["full"], "true")

    LOCK = """version = 4

[[package]]
name = "om-ir"
version = "0.1.0"

[[package]]
name = "om-engine-sys"
version = "0.1.0"
dependencies = ["om-ir", "cc"]

[[package]]
name = "om-core"
version = "0.1.0"
dependencies = ["om-engine-sys"]

[[package]]
name = "om-server"
version = "0.1.0"
dependencies = ["om-core", "serde"]

[[package]]
name = "om-mind"
version = "0.1.0"
dependencies = ["surrealdb 2.0.0"]

[[package]]
name = "om-bench"
version = "0.1.0"
dependencies = ["om-core"]

[[package]]
name = "serde"
version = "1.0.1"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "aa"
dependencies = ["serde_derive"]

[[package]]
name = "serde_derive"
version = "1.0.1"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "bb"

[[package]]
name = "cc"
version = "1.0.0"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "cc"

[[package]]
name = "surrealdb"
version = "2.0.0"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "dd"
"""

    def lock_change(self, old, new):
        self.put("Cargo.lock", self.LOCK)
        self.commit()
        self.put("Cargo.lock", self.LOCK.replace(old, new))
        self.commit()
        r, out = self.run_script("--base", "HEAD^1")
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(out["touched"]), json.loads(out["crates"]), out["full"]

    def test_a_lock_change_touches_the_crates_that_reach_the_changed_package(self):
        # serde_derive is reached only through serde, which only om-server uses.
        touched, crates, full = self.lock_change('checksum = "bb"', 'checksum = "b2"')
        self.assertEqual((touched, crates, full), (["om-server"], ["om-server"], "false"))
        # cc is under om-engine-sys, so every crate above it in the lock reaches it too; om-mind and om-ir do not.
        touched, crates, _ = self.lock_change('version = "1.0.0"\nsource', 'version = "1.0.2"\nsource')
        self.assertEqual(touched, ["om-bench", "om-core", "om-engine-sys", "om-server"])
        self.assertEqual(crates, touched)

    def test_a_package_added_or_dropped_touches_its_users_at_either_end(self):
        touched, _, _ = self.lock_change('dependencies = ["surrealdb 2.0.0"]', 'dependencies = []')
        self.assertEqual(touched, ["om-mind"])
        touched, _, _ = self.lock_change('name = "om-bench"\nversion = "0.1.0"\ndependencies = ["om-core"]',
                                         'name = "om-bench"\nversion = "0.1.0"\ndependencies = ["om-core", "cc"]')
        self.assertEqual(touched, ["om-bench"])

    def test_a_lock_that_does_not_parse_or_changes_format_selects_everything(self):
        for old, new in (('version = 4', 'version = 5'), ('version = 4', 'version = 4\n[[patch.unused]]\nname = "z"\n'), ('[[package]]\nname = "cc"', '[[package]\nname = "cc"')):
            _, crates, full = self.lock_change(old, new)
            self.assertEqual((crates, full), (sorted(CRATES), "true"), new)

    MANIFEST = """[workspace]
members = [
    "crates/om-ir",
    "crates/om-engine-sys",
    "crates/om-core",
    "crates/om-server",
    "crates/om-mind",
]
exclude = ["third_party"]
resolver = "2"

[profile.dev.package.sha2]
opt-level = 1
"""

    def manifest_change(self, old, new, also=None):
        """Scope of a commit that rewrites the workspace manifest (`old` to `new`), with the files in `also`."""
        file = self.root / "Cargo.toml"
        if not file.exists() or file.read_text() != self.MANIFEST:
            self.put("Cargo.toml", self.MANIFEST)
            self.commit()
        self.assertIn(old, self.MANIFEST)
        self.put("Cargo.toml", self.MANIFEST.replace(old, new, 1))
        for path, text in (also or {}).items():
            self.put(path, text)
        self.commit()
        r, out = self.run_script("--base", "HEAD^1")
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(out["touched"]), json.loads(out["crates"]), out["full"]

    ADD_BENCH = ('    "crates/om-mind",\n', '    "crates/om-mind",\n    "crates/om-bench",\n')

    def test_a_new_crate_with_its_member_line_is_a_scoped_change(self):
        # As a pull request adds a crate: its files, the member line, and om-mind starts to use it. The crate and its
        # user are touched by their own files here; what this holds is that the manifest no longer selects everything.
        new = {"crates/om-new/Cargo.toml": '[package]\nname = "om-new"\n[dependencies]\nom-ir = { path = "../om-ir" }\n',
               "crates/om-new/src/lib.rs": "",
               "crates/om-mind/Cargo.toml": '[package]\nname = "om-mind"\n[dependencies]\nom-new = { path = "../om-new" }\n'}
        got = self.manifest_change('    "crates/om-mind",\n', '    "crates/om-mind",\n    "crates/om-new",\n', new)
        self.assertEqual(got, (["om-mind", "om-new"], ["om-mind", "om-new"], "false"))

    def test_a_member_added_goes_with_what_the_lock_and_a_patched_package_touch(self):
        # A pull request that adds a member changes the lock too: both rules run, and neither stops the other.
        self.put("Cargo.lock", self.LOCK)
        self.put("third_party/surrealdb-2.0.0/Cargo.toml", '[package]\nname = "surrealdb"\n')
        self.commit()
        bumped = {"Cargo.lock": self.LOCK.replace('checksum = "bb"', 'checksum = "b2"')}  # under serde: om-server
        self.assertEqual(self.manifest_change(*self.ADD_BENCH, bumped), (["om-bench", "om-server"], ["om-bench", "om-server"], "false"))
        self.put("Cargo.lock", self.LOCK)
        self.commit()
        patched = {"third_party/surrealdb-2.0.0/src/lib.rs": "x"}
        self.assertEqual(self.manifest_change(*self.ADD_BENCH, patched), (["om-bench", "om-mind"], ["om-bench", "om-mind"], "false"))
        for also in ({"Cargo.lock": self.LOCK.replace("version = 4", "version = 5")},   # a lock no rule reads
                     {"Cargo.lock": self.LOCK.replace('[[package]]\nname = "cc"', '[[package]\nname = "cc"')}):
            _, crates, full = self.manifest_change(*self.ADD_BENCH, also)
            self.assertEqual((crates, full), (sorted(CRATES), "true"), also)

    def test_a_crate_that_reads_the_workspace_manifest_is_selected_when_it_changes(self):
        # om-mind's test opens the root manifest: whatever the change to it, that test runs.
        self.put("crates/om-mind/tests/seam.rs", 'let root = dir.join("../../Cargo.toml");\n')
        self.commit()
        self.assertEqual(self.manifest_change('resolver = "2"', 'resolver = "2" # the same value'), ([], ["om-mind"], "false"))
        self.assertEqual(self.manifest_change(*self.ADD_BENCH), (["om-bench"], ["om-bench", "om-mind"], "false"))

    def test_a_crate_that_becomes_a_member_is_touched_though_no_file_of_it_changed(self):
        # om-bench is under crates/ and was no member: nothing but the manifest names it in this change.
        got = self.manifest_change('    "crates/om-mind",\n', '    "crates/om-mind",\n    "crates/om-bench/",\n')
        self.assertEqual(got, (["om-bench"], ["om-bench"], "false"))

    def test_a_manifest_whose_values_are_the_same_selects_no_crate(self):
        for old, new in (('resolver = "2"', 'resolver = "2" # the same value'),
                         ('    "crates/om-ir",\n    "crates/om-engine-sys",\n', '    "crates/om-engine-sys",\n    "crates/om-ir",\n')):
            self.assertEqual(self.manifest_change(old, new), ([], [], "false"), new)

    def test_any_other_change_to_the_workspace_manifest_selects_everything(self):
        for old, new in (("opt-level = 1", "opt-level = 2"),                       # a profile
                         ('resolver = "2"', 'resolver = "1"'),
                         ('exclude = ["third_party"]', 'exclude = []'),
                         ('    "crates/om-mind",\n', ''),                          # a member removed
                         ('    "crates/om-mind",\n', '    "crates/om-mind",\n    "tools/elsewhere",\n'),  # no crate here
                         ('    "crates/om-mind",\n', '    "crates/om-mind",\n    "crates/*",\n'),
                         ('resolver = "2"', 'resolver = "2"\n\n[patch.crates-io]\nserde = { path = "x" }'),
                         ('[workspace]', '[workspace'),                             # does not parse
                         ('members = [', 'members = "crates/om-ir"\nold = ['),    # members is no list
                         ("opt-level = 1", "opt-level = true"),                     # equal to Python, not to cargo
                         ("opt-level = 1", "opt-level = 1.0"),
                         ):
            _, crates, full = self.manifest_change(old, new)
            self.assertEqual((crates, full), (sorted(CRATES), "true"), new)

    def test_a_manifest_the_rule_cannot_read_selects_everything_at_either_end(self):
        # The same unreadable members at both ends, and only a comment between them: "nothing changed" is not known.
        for members in ('members = "crates/om-ir"', 'members = ["crates/om-ir", 1]', ''):
            self.put("Cargo.toml", f"[workspace]\n{members}\n")
            self.commit()
            self.put("Cargo.toml", f"[workspace]\n{members}\n# a comment\n")
            self.commit()
            r, out = self.run_script("--base", "HEAD^1")
            self.assertEqual((r.returncode, out.get("full")), (0, "true"), members + r.stderr)
        # No table under `workspace`, and bytes that are no text: everything, not a failed scope job.
        for body in (b"workspace = 1\n", self.MANIFEST.encode() + b"# caf\xe9\n"):
            self.put("Cargo.toml", self.MANIFEST)
            self.commit()
            (self.root / "Cargo.toml").write_bytes(body)
            self.commit()
            r, out = self.run_script("--base", "HEAD^1")
            self.assertEqual((r.returncode, out.get("full")), (0, "true"), repr(body) + r.stderr)

    def test_a_manifest_that_is_new_or_goes_with_an_unnamed_path_selects_everything(self):
        self.put("Cargo.toml", self.MANIFEST)
        self.commit()
        _, out = self.run_script("--base", "HEAD^1")
        self.assertEqual(out["full"], "true")
        _, crates, full = self.manifest_change('resolver = "2"', 'resolver = "2" # same', {"new-place/file": "x"})
        self.assertEqual((crates, full), (sorted(CRATES), "true"))

    def test_a_deleted_crate_selects_everything(self):
        self.git("rm", "-rq", "crates/om-mind")
        self.commit()
        _, out = self.run_script("--base", "HEAD^1")
        self.assertEqual(out["full"], "true")

    def test_a_file_moved_between_crates_touches_both(self):
        self.put("crates/om-mind/src/m.rs", "fn moved() {}\n" * 9)
        self.commit()
        self.git("mv", "crates/om-mind/src/m.rs", "crates/om-bench/src/m.rs")
        self.commit()
        _, out = self.run_script("--base", "HEAD^1")
        self.assertEqual(json.loads(out["touched"]), ["om-bench", "om-mind"])

    def test_the_reader_mutants_run_for_the_three_files_they_are_made_from_and_for_nothing_else(self):
        for path in ("scripts/bench/spec_s1_read.py", "scripts/bench/tests/test_spec_s1_read.sh",
                     "scripts/bench/tests/spec_s1_reader_mutants.sh"):
            self.put(path, "")
        self.commit()
        for path, want in (("scripts/bench/spec_s1_read.py", "true"), ("scripts/bench/tests/test_spec_s1_read.sh", "true"),
                           ("scripts/bench/tests/spec_s1_reader_mutants.sh", "true"), ("ONE_MIND.md", "false"),
                           ("scripts/bench/inf1_read.py", "false"), ("scripts/bench/spec_s1_read.py.orig", "false"),
                           ("scripts/other/spec_s1_read.py", "false"), ("evidence/spec_s1_reader_mutants.sh", "false"),
                           ("crates/om-ir/src/lib.rs", "false"), ("evidence/read.txt", "false")):
            crates, out = self.scope(path)
            self.assertEqual(out["spec_s1_mutants"], want, path)
            self.assertEqual(out["full"], "false", path)
        # One of the three beside other files, and a deleted one, count; a change that selects everything runs them.
        self.assertEqual(self.scope("ONE_MIND.md", "scripts/bench/spec_s1_read.py")[1]["spec_s1_mutants"], "true")
        (self.root / "scripts/bench/tests/test_spec_s1_read.sh").unlink()
        self.commit()
        self.assertEqual(self.run_script("--base", "HEAD^1")[1]["spec_s1_mutants"], "true")
        _, out = self.scope("scripts/ci/scope.py")
        self.assertEqual((out["spec_s1_mutants"], out["full"]), ("true", "true"))
        self.assertEqual(self.run_script("--full")[1]["spec_s1_mutants"], "true")

    def test_the_reader_mutants_run_whatever_else_changed_with_one_of_their_files(self):
        """One of the three files counts wherever it sorts in the change and whatever the other files select."""
        for path in ("scripts/bench/spec_s1_read.py", "scripts/bench/tests/test_spec_s1_read.sh",
                     "scripts/bench/tests/spec_s1_reader_mutants.sh"):
            self.put(path, "")
        self.commit()
        for paths, crates in (
                (("scripts/bench/spec_s1_read.py", "scripts/verify/later.sh"), []),  # a path that sorts after it
                (("crates/om-ir/src/lib.rs", "scripts/bench/spec_s1_read.py"), ["om-engine-sys", "om-ir"]),  # a crate
                (("native/rt/a.cpp", "scripts/bench/tests/spec_s1_reader_mutants.sh"), ["om-core", "om-engine-sys"]),
                (("ONE_MIND.md", "evidence/new.txt", "scripts/bench/tests/test_spec_s1_read.sh"), []),  # three files
                (("evidence/read.txt", "scripts/bench/spec_s1_read.py"), ["om-mind"])):  # a file a crate's test reads
            got, out = self.scope(*paths)
            self.assertEqual((out["spec_s1_mutants"], out["full"], got), ("true", "false", crates), paths)
        # A file of the three that the change adds counts as one that it edits or deletes.
        (self.root / "scripts/bench/tests/test_spec_s1_read.sh").unlink()
        self.commit()
        self.put("scripts/bench/tests/test_spec_s1_read.sh", "back\n")
        self.commit()
        r, out = self.run_script("--base", "HEAD^1")
        self.assertEqual((r.returncode, out["spec_s1_mutants"], out["full"]), (0, "true", "false"), r.stderr)

    def test_the_reader_mutants_run_beside_each_file_that_has_a_rule_of_its_own(self):
        """The lock, the workspace manifest, a patched package, the parity runner, the adjustment log and the sandbox
        each have their own rule in the script. None of them takes the mutants away, and each still selects what it
        selects alone. The lock and the manifest here are ones the script can read: an empty lock selects everything,
        and everything runs the mutants whatever the rule says."""
        reader = "scripts/bench/spec_s1_read.py"
        self.put(reader, "")
        self.put("Cargo.lock", self.LOCK)
        self.put("Cargo.toml", self.MANIFEST)
        self.put("third_party/surrealdb-2.0.0/Cargo.toml", '[package]\nname = "surrealdb"\n')
        self.commit()
        bench = self.MANIFEST.replace(*self.ADD_BENCH, 1)
        for n, (path, text, crates, again, alone, native) in enumerate((
                ("Cargo.lock", self.LOCK.replace('"bb"', '"b2"'), ["om-server"], self.LOCK.replace('"bb"', '"b3"'), ["om-server"], "false"),
                ("Cargo.toml", bench, ["om-bench"], bench + "# the same values\n", [], "false"),
                ("third_party/surrealdb-2.0.0/src/lib.rs", "x\n", ["om-mind"], "y\n", ["om-mind"], "false"),
                ("sandbox/mlx-executor/parity/src/main.rs", "x\n", [], "y\n", [], "true"),
                ("adjustment-log/2026-12-24-a.row", "x\n", [], "y\n", [], "false"),
                ("sandbox/notes/a.txt", "x\n", [], "y\n", [], "false"))):
            # With the reader, then the same file changed again alone: the mutants follow the reader, not the file.
            for with_reader, text, want in ((True, text, crates), (False, again, alone)):
                self.put(path, text)
                if with_reader:
                    self.put(reader, f"{n}\n")
                self.commit()
                r, out = self.run_script("--base", "HEAD^1")
                self.assertEqual(r.returncode, 0, r.stderr)
                got = (out["spec_s1_mutants"], out["full"], json.loads(out["crates"]), out["native"])
                self.assertEqual(got, ("true" if with_reader else "false", "false", want, native), (path, with_reader))
        # And beside all of them but the manifest at once, so that the number of files in a change is no rule either.
        for path, text in (("Cargo.lock", self.LOCK.replace('"bb"', '"b4"')), (reader, "all\n"),
                           ("third_party/surrealdb-2.0.0/src/lib.rs", "z\n"), ("sandbox/mlx-executor/parity/src/main.rs", "z\n"),
                           ("adjustment-log/2026-12-24-a.row", "z\n"), ("sandbox/notes/a.txt", "z\n")):
            self.put(path, text)
        self.commit()
        r, out = self.run_script("--base", "HEAD^1")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual((out["spec_s1_mutants"], out["full"], json.loads(out["crates"]), out["native"]),
                         ("true", "false", ["om-mind", "om-server"], "true"))

    def test_full_is_everything_and_a_missing_base_fails(self):
        _, out = self.run_script("--full")
        self.assertEqual((json.loads(out["crates"]), out["full"]), (sorted(CRATES), "true"))
        r, out = self.run_script("--base", "0" * 40)
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(out, {})

    def test_the_map_of_this_repository_is_cargos(self):
        """The hand-read manifests give the edges `cargo metadata` gives, where cargo is installed."""
        try:
            r = subprocess.run(["cargo", "metadata", "--format-version", "1", "--no-deps", "--offline"], cwd=ROOT,
                               capture_output=True, text=True)
        except FileNotFoundError:
            self.skipTest("no cargo")
        self.assertEqual(r.returncode, 0, r.stderr)
        packages = json.loads(r.stdout)["packages"]
        names = {p["name"] for p in packages}
        sys.path.insert(0, str(SCRIPT.parent))
        import scope
        mine = {name: deps for name, (_, deps) in scope.workspace(ROOT).items()}
        self.assertEqual(mine, {p["name"]: {d["name"] for d in p["dependencies"]} & names for p in packages})


GATE = ".github/workflows/gate.yml"
sys.path.insert(0, str(SCRIPT.parent))
import scope as rules  # noqa: E402

STEP = '      - name: One more check\n        run: "true"\n\n'
ALL = list(rules.JOBS)
EVERY = list(rules.EVERY)


class Workflow(Scratch):
    """An edit of this repository's own gate.yml, in a scratch repository that holds it and the scripts it names."""

    def setUp(self):
        super().setUp()
        self.text = (ROOT / GATE).read_text()
        self.put(GATE, self.text)
        for name in ("scope.py", "tested.py", "step_times.py", "system_gate.sh", "rustdoc-codes", "metal_compile.sh"):
            self.put(f"scripts/ci/{name}", "#\n")
            if (ROOT / f"scripts/ci/tests/test_{name}").exists():
                self.put(f"scripts/ci/tests/test_{name}", f"# {name}\n")
        self.put("Cargo.lock", Scope.LOCK)
        self.commit()

    def edit(self, *pairs, tested=False):
        """The script's answer after these replacements in the workflow; what it answers is always one commit's change."""
        text = self.text
        for old, new in pairs:
            self.assertEqual(text.count(old), 1, old)
            text = text.replace(old, new)
        self.put(GATE, text)
        return self.answer(tested)

    def answer(self, tested=False):
        self.commit()
        r, out = self.run_script("--base", "HEAD^1", *(["--tested"] if tested else []))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.git("reset", "-q", "--hard", "HEAD^1")
        return {k: json.loads(v) if v[:1] == "[" else v for k, v in out.items()}

    def runs(self, out, jobs, whole=(), crates=(), full="false"):
        self.assertEqual((out["jobs"], out["whole"], out["packages"], out["full"]),
                         (list(jobs), list(whole), " ".join(f"-p {c}" for c in sorted(crates)), full))

    def test_every_job_of_the_workflow_has_a_rule_and_asks_for_itself(self):
        jobs = rules.workflow_jobs(self.text)
        self.assertEqual(list(jobs), ["", "scope", *ALL])
        conditions = 0
        for job in ALL:
            asked = re.findall(r"^    if:.*fromJSON\(needs\.scope\.outputs\.jobs\), '([^']+)'\)", jobs[job][0], re.M)
            self.assertEqual(asked, [job])
            for part in jobs[job]:
                # A step with a condition on the crates runs too when its job's text changed, and a step that runs
                # the tests of a feature alone then runs whole suites. The two lists of packages already hold every
                # crate then, and `parity` is true.
                for line in part.split("\n"):
                    if re.search(r"needs\.scope\.outputs\.(?!jobs|packages|mlx_packages|mlx_features|parity|whole)", line):
                        conditions += 1
                        self.assertIn(f"contains(fromJSON(needs.scope.outputs.whole), '{job}')", line)
        self.assertGreater(conditions, 10)
        self.assertEqual(self.text.count("needs.scope.outputs.jobs"), len(ALL))

    def test_the_rule_table_is_held_to_the_code_in_every_run(self):
        # A change of ONE_MIND.md alone selects no crate, so G-AI-2 has a step of its own, with no condition and nothing
        # that lets it fail: these two lines and no other.
        steps = [[line.strip() for line in part.split("\n") if line.strip() and not line.strip().startswith("#")]
                 for part in rules.workflow_jobs(self.text)["gate"][1:]]
        self.assertEqual([step for step in steps if "G-AI-2" in step[0]],
                         [["- name: G-AI-2, the rule table of ONE_MIND §3.4.4 is the code's",
                           "run: cargo test --quiet --package om-intel --lib"]])

    def test_no_check_of_the_scripts_job_has_a_condition_or_may_fail(self):
        # A check there is a plain call of one script. Any other line stands here, word for word: a condition, a pipe, `|| true`,
        # another shell or a value from GitHub could keep a check from running or from failing.
        call = r"(python3 -I -B|bash) scripts/[\w/.-]+\.(py|sh)"
        plain = re.compile(rf" {{6}}- name: .*| {{8}}run: ({call}|\|)| {{10}}{call}| *(#.*)?")
        self.assertEqual([line.strip() for line in "\n".join(rules.workflow_jobs(self.text)["scripts"]).split("\n") if not plain.fullmatch(line)], [
            "name: scripts and readers", "needs: scope", "if: contains(fromJSON(needs.scope.outputs.jobs), 'scripts')", "runs-on: ubuntu-latest",
            "timeout-minutes: 15",
            "uses: actions/checkout@v7", "with:", "fetch-depth: 0",
            "run: python3 -I -B crates/om-ple/readers/tests/test_om_read.py Ifc Broken Data Xlsx Csv Eml Numbers Cli DevTaskForms Units Statements Claims Zip Fcstd Pptx Values",  # the readers' own tests, beside the readers
            "env:", "MUTANTS: ${{ needs.scope.outputs.spec_s1_mutants == 'true' || contains(fromJSON(needs.scope.outputs.whole), 'scripts') }}",
            'if [ "$MUTANTS" = false ]; then',
            'echo "mutants not run: none of the three files they are made from changed (scripts/ci/scope.py)"', "else",
            "bash scripts/bench/tests/spec_s1_reader_mutants.sh", "fi",
            "env:", "PYTHONPATH: ${{ runner.temp }}/kit",
            'python3 -m pip install --quiet --no-deps --only-binary=:all: --require-hashes --target "$PYTHONPATH" -r scripts/repro/requirements.txt',
            "bash scripts/repro/all.sh --verdicts"])
        # Of the whole workflow only a report's upload may fail.
        self.assertEqual(re.findall(r"- name: (.*)\n +continue-on-error: true\n", self.text), ["Keep the crate map"])
        self.assertEqual(self.text.count("continue-on-error:"), 1)

    def test_what_brings_each_job_into_a_run(self):
        nothing = {"crates": set(), "touched": set(), "native": False, "native_suites": False}
        for cause, jobs in ((None, []), (("crates", {"om-memory"}), ["memory"]), (("crates", {"om-mind"}), ["mind"]),
                            (("crates", {"om-hosted"}), ["mind"]), (("crates", {"om-code"}), ["code-c-family"]),
                            (("crates", {"om-harness-model"}), []),
                            (("touched", {"om-harness-model"}), ["memory", "mind", "code-c-family"]),
                            *((("touched", {c}), ["system"]) for c in ("om-server", "om-sched", "om-drive")),
                            (("touched", {"om-seal"}), []),
                            *((("crates", {c}), ["mlx-cpu"]) for c in ("om-engine-sys", "om-core", "om-drive", "om-server")),
                            (("native", True), ["mlx-cpu", "metal-text", "metal-compile"]), (("native_suites", True), ["native"])):
            found = nothing | dict([cause] if cause else [])
            self.assertEqual([job for job, runs in rules.JOBS.items() if runs(found)], EVERY + jobs, cause)

    def test_what_a_run_leaves_to_the_gate_job_the_gate_job_of_that_run_does(self):
        """On this repository, for a change of each crate alone."""
        crates = rules.workspace(ROOT)

        def built_from(crate):
            found, todo = set(), [crate]
            while todo:
                name = todo.pop()
                if name not in found:
                    found.add(name)
                    todo.extend(crates[name][1])
            return found
        # Two legs of the system gate are tests of the server, and a change that can reach the server brings them.
        for crate in ("om-harness-model", "om-seal"):
            self.assertNotIn(crate, built_from("om-server"))
        for crate in crates:
            touched = {crate}
            packages = touched | {c for c, (_, deps) in crates.items() if crate in deps}
            jobs = {job for job, runs in rules.JOBS.items()
                    if runs({"crates": packages, "touched": touched, "native": False, "native_suites": False})}
            if crate in ("om-harness-model", "om-seal"):
                self.assertIn("om-harness-model", packages)
            # The narrowed steps: the harness's suite with a feature, and the server's programs without an engine.
            if jobs & {"memory", "code-c-family"}:
                self.assertIn("om-harness-model", packages, crate)
        self.assertTrue(set(rules.MLX) <= crates.keys())

    def test_the_system_gate_tests_the_server_built_for_release_and_the_harness_as_the_gate_job_does(self):
        script, first = "scripts/ci/system_gate.sh", ("--release ", "om-server", "relay_load", "")
        said, by_hand = self.calls("cargo", script), self.calls("cargo", f"{script} --archived")
        self.assertEqual([line for line in by_hand if line not in said], by_hand[1:2])
        legs = [re.fullmatch(r"test --locked (--release )?-p (\S+) --test (\w+) -- (--ignored )?--exact (\S+)(?: --nocapture)?", line)
                for line in by_hand]
        self.assertEqual([(leg[1] or "", leg[2], leg[3], leg[4] or "") for leg in legs],
                         [first, (*first[:3], "--ignored "), (*first[:2], "limits_attack", "--ignored "),
                          *[("", "om-harness-model", "suite", "")] * 2])
        for leg in legs:  # with --exact a name that no test has is no failure
            file, _, test = leg[5].rpartition("::")
            path = f"crates/{leg[2]}/tests/" + (f"suite/{file}.rs" if file else f"{leg[3]}.rs")
            ignored = r"#\[ignore.*\]\n" if leg[4] else ""
            self.assertRegex((ROOT / path).read_text(), rf"(?m)^#\[test\]\n{ignored}fn {test}\(")

    def test_a_leg_that_fails_or_runs_no_test_fails_the_system_gate_and_the_step_that_runs_it(self):
        script = "scripts/ci/system_gate.sh"
        legs = [line.split("--exact ")[1].split()[0] for line in self.calls("cargo", script)]
        self.assertEqual(len(set(legs)), 4)
        self.put(script, (ROOT / script).read_text())
        (self.root / script).chmod(0o755)
        self.put("bin/cargo", """#!/bin/sh
case "$*" in *"$LEG"*) echo "test result: $SAID"; exit "$STATUS" ;; esac
echo "test result: ok. 1 passed; 0 failed"
""")
        (self.root / "bin/cargo").chmod(0o755)
        good = ("ok. 1 passed; 0 failed", "0")
        bad = (("FAILED. 0 passed; 1 failed", "101"), ("ok. 1 passed; 0 failed", "101"), ("ok. 0 passed; 0 failed; 11 filtered out", "0"))
        for command in (script, self.step("system", "System gate")[0]):
            for leg, (said, status) in [(legs[0], good), *((leg, answer) for leg in legs for answer in bad)]:
                r = subprocess.run(["bash", "-e", "-c", command], cwd=self.root, capture_output=True, text=True,
                                   env=os.environ | {"PATH": f"{self.root / 'bin'}:{os.environ['PATH']}", "LEG": leg, "SAID": said,
                                                     "STATUS": status, "GITHUB_STEP_SUMMARY": "/dev/null"})
                self.assertEqual((r.returncode, r.stdout.count("\nFAIL  "), r.stdout.count("\npass  ")),
                                 (0, 0, 4) if (said, status) == good else (1, 1, 3), (command, leg, said, r.stdout + r.stderr))

    def value(self, expression, outputs, main=False):
        """What GitHub makes of one of this workflow's expressions, from the scope job's outputs."""
        text = re.sub(r"^\$\{\{ (.*) \}\}$", r"\1", expression)
        text = re.sub(r"contains\(fromJSON\((needs\.scope\.outputs\.\w+)\), ('[^']*')\)", r"(\2 in json.loads(\1))", text)
        text = re.sub(r"needs\.scope\.outputs\.(\w+)", r"outputs['\1']", text)
        text = text.replace("github.ref == 'refs/heads/main'", str(main)).replace("steps.cache.outputs.cache-hit", "'true'")
        text = re.sub(r"!(?!=)", " not ", text.replace("||", " or ").replace("&&", " and "))
        return eval(text, {"__builtins__": {}, "json": json, "outputs": outputs})  # the workflow's own text, tested here

    def conditions(self):
        """(job, step, key, expression) of every line of the workflow that reads what the scope job says."""
        for job, parts in rules.workflow_jobs(self.text).items():
            for part in parts:
                name = re.match(r"      - name: (.*)", part)
                for key, expression in re.findall(r"^ +(\w+(?:-if)?): (.*needs\.scope\.outputs\..*)$", part, re.M):
                    yield job, name and name[1], key, expression

    def test_a_full_run_leaves_no_step_out_and_shortens_none(self):
        declared = dict(re.findall(r"^      (\w+): \$\{\{ steps\.scope\.outputs\.(\w+) \}\}$", self.text, re.M))
        r, full = self.run_script("--full")
        self.assertEqual({name: name for name in full}, declared, r.stderr)
        self.put("crates/om-ir/src/lib.rs", "// x\n")
        one = {k: v if isinstance(v, str) else json.dumps(v) for k, v in self.answer().items()}
        # Every crate the workflow asks for by name is one of this repository's, not of the scratch one.
        full["crates"] = full["touched"] = json.dumps(sorted(rules.workspace(ROOT)))
        shorter, asked = [], 0
        for job, step, key, expression in self.conditions():
            if key == "if" and "metal-text" not in expression:
                asked += 1
                self.assertIs(self.value(expression, full), True, (job, step))
            if key in ("WHOLE", "MUTANTS"):
                shorter.append((job, key))
                self.assertIs(self.value(expression, full), True, (job, step))
                self.assertIs(self.value(expression, one), False, (job, step))
                self.assertIs(self.value(expression, one | {"whole": json.dumps([job])}), True, (job, step))
        self.assertEqual(shorter, [("scripts", "MUTANTS"), ("memory", "WHOLE"), ("code-c-family", "WHOLE"),
                                   ("code-c-family", "WHOLE"), ("mlx-cpu", "WHOLE")])
        self.assertGreater(asked, 20)
        for job, parts in rules.workflow_jobs(self.text).items():  # what a step shortens by, it is told
            for part in parts:
                self.assertEqual("$WHOLE" in part, "\n          WHOLE: " in part, job)

    def test_a_step_or_job_runs_by_what_the_scope_job_says_and_by_nothing_else(self):
        """But for what is the same in every run: a condition these tests do not read could leave a step out at night."""
        for job, parts in rules.workflow_jobs(self.text).items():
            for condition in re.findall(r"^ +if: ?(.*)$", "\n".join(parts), re.M) if job not in ("", "scope") else ():
                if "needs.scope.outputs." not in condition:
                    self.assertIn(condition, ("always()", "matrix.half == 'portable'", "matrix.half == 'MLX CPU'"), job)

    def test_the_night_and_a_run_by_hand_test_everything(self):
        self.assertRegex(self.text, r'(?m)^  workflow_dispatch:\n  schedule:\n    - cron: "')
        script, _ = self.step("scope", "Name the jobs to run and the crates to test")
        for event, said in (("schedule", "--full"), ("workflow_dispatch", "--full"), ("pull_request", "--base HEAD^1"),
                            ("push", "--base 1a2b")):
            self.assertEqual(self.calls("python3", script, EVENT=event, BEFORE="1a2b", TESTED="", GITHUB_STEP_SUMMARY="/dev/null"),
                             [f"-I -B scripts/ci/scope.py {said}"])

    def test_a_feature_jobs_commands_name_its_crates_with_the_feature(self):
        own, both = (f"-p {c} --features {c}/edge" for c in ("om-harness-model", "om-memory"))
        for crates, whole, want in (([], [], own), (["om-memory"], [], f"{own} {both}"), ([], ["memory"], f"{own} {both}"),
                                    (["om-mind"], ["mind"], own)):
            self.assertEqual(self.listed("memory", "EDGE", {"crates": json.dumps(crates), "whole": json.dumps(whole)}), want)
        self.assertEqual(self.listed("mind", "MIND", {}),
                         "-p om-mind -p om-harness-model --features om-mind/surreal,om-harness-model/mind")
        for job, feature in (("memory", r"\$EDGE"), ("mind", r"\$MIND|-p om-hosted --features tls,edge"),
                             ("code-c-family", r"-p \S+ --features c-family"), ("mlx-cpu", r'\$PACKAGES --features "\$FEATURES"')):
            commands = re.findall(r"\bcargo (?:clippy|test) (.*)", "\n".join(rules.workflow_jobs(self.text)[job]))
            self.assertGreater(len(commands), 1, job)
            for command in commands:
                self.assertRegex(command, rf"^(?:{feature})(?: |;|$)", job)

    def test_the_parity_runner_is_built_when_the_scope_says_so(self):
        [(job, _, key, expression)] = [c for c in self.conditions() if c[1] == "Build the PR-MLX-3 parity runner on the CPU backend"]
        self.assertEqual((job, key), ("mlx-cpu", "if"))
        for parity in (True, False):
            self.assertIs(self.value(expression, {"parity": str(parity).lower()}), parity)

    def test_the_harness_runs_with_the_c_family_when_the_gate_job_runs_its_suite(self):
        [(_, _, _, expression)] = [c for c in self.conditions()
                                   if c[1:3] == ("Test om-harness-model with the c-family feature", "if")]
        for crates, whole, want in ((["om-code"], [], False), (["om-code", "om-harness-model"], [], True),
                                    (["om-code"], ["code-c-family"], True)):
            self.assertIs(self.value(expression, {"crates": json.dumps(crates), "whole": json.dumps(whole)}), want)

    def test_the_marks_the_rules_look_for_each_stand_once_where_they_should(self):
        jobs = rules.workflow_jobs(self.text)
        self.assertEqual([sum(mark in part for part in jobs[job]) for job, mark in
                          (("scope", rules.SCOPE_STEP), ("gate", rules.GATE_TESTS))], [1, 1])
        self.assertEqual({job for job in ALL if rules.place(jobs[job], rules.CACHE_STEP)},
                         {"gate", "memory", "system", "mind", "code-c-family", "mlx-cpu"})
        self.assertLess(rules.place(jobs["scope"], "scripts/ci/tested.py"), rules.place(jobs["scope"], rules.SCOPE_STEP))

    def test_a_check_added_at_the_end_of_a_job_of_every_run_runs_no_crate(self):
        self.runs(self.edit(("  scripts:\n", STEP + "  scripts:\n")), EVERY)
        self.runs(self.edit(("  native:\n", STEP + "  native:\n")), EVERY)

    def test_a_change_at_or_above_the_gate_jobs_tests_runs_the_tests_of_every_crate(self):
        for old, new in (("      - name: Tests of the crates in scope\n", STEP + "      - name: Tests of the crates in scope\n"),
                         ("        run: cargo test $PACKAGES\n", "        run: cargo test $PACKAGES --quiet\n"),
                         ('(run 51662091640).\n      CARGO_PROFILE_DEV_DEBUG: "0"\n', '(run 51662091640).\n      CARGO_PROFILE_DEV_DEBUG: "1"\n')):
            self.runs(self.edit((old, new)), EVERY, ["gate"], CRATES)

    def test_a_change_below_the_gate_jobs_tests_and_above_a_step_with_a_condition_runs_those_steps(self):
        for old, new, whole in (("      - name: TypeScript 7.1 beta and the app edge", STEP + "      - name: TypeScript 7.1 beta and the app edge", ["gate"]),
                                ("scripts/checks/ts_views.py", "scripts/checks/ts_views.py --all", ["gate"]),  # the last such step itself
                                ("      - name: om-freeze verify\n", STEP + "      - name: om-freeze verify\n", [])):
            self.runs(self.edit((old, new)), EVERY, whole)

    def test_a_change_at_or_above_the_mutants_step_runs_the_mutants_and_one_below_it_does_not(self):
        for name, whole in (("PR-AI-1 runner and reader tests", ["scripts"]), ('"SPEC-S1 reader: tests and mutants"', ["scripts"]),
                            ('"GDN-REPLAY reader: tests"', []), ('"The CI\'s own scripts: tests"', [])):
            self.runs(self.edit((f"      - name: {name}\n", f"      - name: {name} \n")), EVERY, whole)
        self.runs(self.edit(("    name: scripts and readers\n", "    name: readers and scripts\n")), EVERY, ["scripts"])

    def test_the_first_change_of_a_job_counts_and_not_the_last(self):
        self.put("scripts/ci/root_tests.sh", "# changed\n")
        self.put("scripts/ci/step_times.py", "# changed\n")
        self.runs(self.edit(("        run: cargo test $PACKAGES\n", "        run: cargo test $PACKAGES --quiet\n"),
                            ("      - name: edge_table.py tests\n", "      - name: edge_table.py's tests\n")),
                  EVERY, ["gate", "scripts"], CRATES)

    def test_a_job_whose_text_changed_runs_whole_and_no_other_does(self):
        for old, job in (("run: cargo clippy $EDGE", "memory"), ("run: cargo clippy $MIND", "mind"),
                         ("system_gate.sh 2>&1", "system"), ("run: cargo clippy -p om-code", "code-c-family"),
                         ("gen_fx_tables.py --check", "native"), ("if [ \"$MUTANTS\" = false ]", "scripts")):
            self.runs(self.edit((old, old + " # ")), [j for j in ALL if j in (*EVERY, job)], [job])
        out = self.edit(("Build the PR-MLX-3 parity runner", "Build the parity runner"))
        self.runs(out, [*EVERY, "mlx-cpu"], ["mlx-cpu"])
        self.assertEqual((out["mlx_packages"], out["parity"]), ("-p om-engine-sys -p om-core -p om-drive -p om-server", "true"))

    def listed(self, job, name, outputs):
        """A job's list of packages and features (EDGE, MIND), as GitHub hands it to the job's steps."""
        [text] = re.findall(rf"^      {name}: (?:>-\n)?(.*\n(?:        .*\n)*)", rules.workflow_jobs(self.text)[job][0] + "\n", re.M)
        return " ".join(re.sub(r"\$\{\{.*?\}\}", lambda found: self.value(found[0], outputs), text).split())

    def step(self, job, name):
        """A step's script, and what its `env` gives it as it stands."""
        [part] = [part for part in rules.workflow_jobs(self.text)[job][1:] if f"- name: {name}\n" in part]
        said, script = part.split("        run: |\n")
        return textwrap.dedent(script), dict(re.findall(r"^          ([A-Z_]+): ([^$\n]*)$", said, re.M))

    def calls(self, program, script, **env):
        """The arguments of each call of a program that a script makes in this repository, the program itself left out."""
        self.put(f"bin/{program}", '#!/bin/sh\necho "$@" >> "$CALLS"\necho "test result: ok. 1 passed; 0 failed"\n')
        (self.root / f"bin/{program}").chmod(0o755)
        self.put("calls", "")
        r = subprocess.run(["bash", "-e", "-c", script], cwd=ROOT, capture_output=True, text=True,
                           env=os.environ | env | {"PATH": f"{self.root / 'bin'}:{os.environ['PATH']}", "CALLS": str(self.root / "calls")})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return (self.root / "calls").read_text().splitlines()

    def cargo(self, job, name, **env):
        script, said = self.step(job, name)
        return self.calls("cargo", script, **said | env)

    def test_a_feature_job_runs_the_files_of_the_harness_suite_that_reach_its_feature(self):
        suite = ROOT / "crates/om-harness-model/tests/suite"
        nothing = {"crates": "[]", "whole": "[]"}
        edge = self.listed("memory", "EDGE", nothing)
        for job, name, packages, feature, mark in (
                ("memory", "Test with the edge feature", edge, "edge", '"--memory"'),
                ("code-c-family", "Test om-harness-model with the c-family feature",
                 "-p om-harness-model --features c-family", "c-family", '"(digest|seams)"')):
            self.assertEqual(self.cargo(job, name, EDGE=edge, WHOLE="true"), [f"test {packages}"])
            [line] = self.cargo(job, name, EDGE=edge, WHOLE="false")
            command, files = line.split(" -- ")
            self.assertEqual(command, f"test {packages} --test suite")
            files = {name.removesuffix("::") for name in files.split(" ")}
            for file in suite.rglob("*.rs"):
                text = file.read_text()
                if f'feature = "{feature}"' in text and file.stem != "main":
                    self.assertIn(file.stem, files)
                self.assertEqual(file.stem in files, bool(re.search(mark, text)), file.name)
                if file.stem in files:  # a helper that held it would hide the files that call the helper
                    self.assertEqual(file.parent, suite)
                    self.assertRegex(text, r"(?m)^#\[test\]$", file.name)
                    self.assertRegex((suite / "main.rs").read_text(), rf"(?m)^mod {file.stem};$")
            # These steps run the suite and not the crate's unit tests, which the gate job runs without the feature.
            for file in (ROOT / "crates/om-harness-model/src").rglob("*.rs"):
                if f'feature = "{feature}"' in (text := file.read_text()):
                    self.assertNotIn("#[test]", text, f"{file.name}: a unit test beside code of {feature} runs with it only at night")
        # With om-memory in scope its own tests run too, all of them, under the same list of packages.
        edge = self.listed("memory", "EDGE", nothing | {"crates": '["om-memory"]'})
        first, second = self.cargo("memory", "Test with the edge feature", EDGE=edge, WHOLE="false")
        self.assertTrue(first.startswith(f"test {edge} --test suite -- "))
        command, *run = second.split(" --test ")
        self.assertEqual((command, set(run)), (f"test {edge} --lib",
                         {file.stem for file in (ROOT / "crates/om-memory/tests").glob("*.rs")}))

    def test_the_c_family_job_leaves_out_the_rust_parsers_tests_alone(self):
        name, command = "Test om-code with the c-family feature", "test -p om-code --features c-family"
        self.assertEqual(self.cargo("code-c-family", name, WHOLE="true"), [command])
        self.assertEqual(self.cargo("code-c-family", name, WHOLE="false"), [f"{command} -- --skip h_parse::"])
        text = (ROOT / "crates/om-code/tests/suite/h_parse.rs").read_text()
        self.assertNotRegex(text, r"c_family|CFamily|c-family|link_repository")

    def test_the_mlx_job_leaves_out_the_servers_programs_that_start_no_engine(self):
        name, crates = "Test the MLX feature crates in scope on the CPU backend", rules.MLX
        packages, features = " ".join(f"-p {c}" for c in crates), ",".join(f"{c}/mlx" for c in crates)
        env = {"PACKAGES": packages, "FEATURES": features}
        self.assertEqual(self.cargo("mlx-cpu", name, WHOLE="true", **env), [f"test {packages} --features {features}"])
        [line] = self.cargo("mlx-cpu", name, WHOLE="false", **env)
        command, *run = line.split(" --test ")
        self.assertEqual(command, f"test {packages} --features {features} --lib --bins")
        programs = {c: {file.stem for file in (ROOT / "crates" / c / "tests").glob("*.rs")} for c in crates}
        left = set().union(*programs.values()) - set(run)
        self.assertEqual(left, set(re.search(r"^ +NO_ENGINE: (.*)$", self.text, re.M)[1].split()))
        self.assertTrue(left and left <= programs["om-server"])
        manifest = tomllib.loads((ROOT / "crates/om-server/Cargo.toml").read_text())
        self.assertFalse(left & {test["name"] for test in manifest["test"] if "mlx" in test.get("required-features", [])})
        for program in left:
            self.assertNotIn('feature = "mlx"', (ROOT / f"crates/om-server/tests/{program}.rs").read_text())
        [line] = self.cargo("mlx-cpu", name, WHOLE="false", PACKAGES="-p om-core", FEATURES="om-core/mlx")
        self.assertEqual(set(line.split(" --test ")[1:]), programs["om-core"])

    def test_two_steps_run_four_tests_at_a_time_and_no_job_does(self):
        # On a job the number would be part of the name its cache is saved under: rust-cache reads every RUST* there.
        held = [(job, n > 0, part.count('RUST_TEST_THREADS: "4"')) for job, parts in rules.workflow_jobs(self.text).items()
                for n, part in enumerate(parts) if "RUST_TEST_THREADS" in part]
        self.assertEqual(held, [("gate", True, 1), ("mlx-cpu", True, 1)])

    def test_jobs_that_hand_each_other_an_artifact_run_together(self):
        for old in ("Capture every kernel's text", "Compile every kernel text"):
            self.runs(self.edit((old, old + " now")), [*EVERY, "metal-text", "metal-compile"], ["metal-compile", "metal-text"])

    def test_the_crates_in_scope_run_beside_a_changed_job(self):
        self.put("crates/om-server/src/lib.rs", "// x\n")
        out = self.edit(("run: cargo clippy $MIND", "run: cargo clippy  $MIND"))
        self.runs(out, [*EVERY, "system", "mind", "mlx-cpu"], ["mind"], ["om-server"])
        self.assertEqual(out["crates"], ["om-server"])
        self.assertEqual(out["mlx_packages"], "-p om-server")

    def test_what_reaches_every_job_selects_everything(self):
        for old, new in (("permissions:\n  contents: read\n\n", "permissions:\n  contents: write\n\n"),
                         ("  pull_request:\n", "  pull_request:\n    branches: [main]\n"),
                         ("jobs:\n  scope:\n", "env:\n  CARGO_TERM_COLOR: never\njobs:\n  scope:\n"),
                         ("      full: ${{ steps.scope.outputs.full }}\n", ""),
                         ("scope.py --base 'HEAD^1' ;;", "scope.py --base 'HEAD^2' ;;"),
                         ("      - name: Name the jobs to run", STEP + "      - name: Name the jobs to run")):
            self.runs(self.edit((old, new)), ALL, [], CRATES, "true")

    def test_the_scope_jobs_steps_below_the_one_that_decides_move_no_other_job(self):
        self.runs(self.edit(("      - name: Crate map\n", STEP + "      - name: Crate map\n")), EVERY)

    def test_a_comment_is_no_change_and_a_line_of_a_script_that_looks_like_one_is(self):
        self.runs(self.edit(("  # Packet SYS (", "  # The packet SYS ("), ("      # The suite builds the om-server binary with --offline (see the memory job).\n", "")), EVERY)
        self.runs(self.edit(("          src=$GEO_SRC\n", "          # one\n          src=$GEO_SRC\n")), [*EVERY, "mind"], ["mind"])

    def test_a_layout_the_rules_cannot_read_selects_everything_at_either_end(self):
        for old, new in (("  memory:\n", "  memory: # the short-term one\n"), ("  memory:\n", "  'memory':\n"),
                         ("jobs:\n  scope:\n", "jobs: # all\n  scope:\n"), ("  memory:\n", "  gate:\n"),
                         ("  memory:\n", "defaults:\n  run: {}\n  memory:\n"), ("  memory:\n", "   memory:\n"),
                         ("      - name: Test with the edge feature\n", "      -  name: Test with the edge feature\n"
                                                                        "    env: {}\n")):
            self.runs(self.edit((old, new)), ALL, [], CRATES, "true")
            self.put(GATE, self.text.replace(old, new))
            self.commit()
            self.put(GATE, self.text)
            self.runs(self.answer(), ALL, [], CRATES, "true")
            self.git("reset", "-q", "--hard", "HEAD^1")
        (self.root / GATE).unlink()
        self.runs(self.answer(), ALL, [], CRATES, "true")

    def test_a_new_job_without_a_rule_selects_everything(self):
        self.runs(self.edit(("  memory:\n", "  extra:\n    runs-on: ubuntu-latest\n    steps:\n" + STEP + "  memory:\n")),
                  ALL, [], CRATES, "true")

    def script(self, *paths):
        for path in paths:
            self.put(path, "# changed\n")
        return self.answer()

    def test_a_script_of_the_ci_changes_the_jobs_that_name_it(self):
        self.runs(self.script("scripts/ci/system_gate.sh"), [*EVERY, "system"], ["system"])
        self.runs(self.script("scripts/ci/rustdoc-codes"), EVERY, ["gate"], CRATES)
        self.runs(self.script("scripts/ci/metal_compile.sh"), [*EVERY, "metal-text", "metal-compile"], ["metal-compile", "metal-text"])

    def test_a_crate_that_reads_the_workflow_or_a_script_of_the_ci_is_selected_when_it_changes(self):
        self.put("crates/om-mind/tests/ci.rs", 'let p = "../../.github/workflows/gate.yml";\nlet q = "../../scripts/ci/step_times.py";\n')
        self.commit()
        self.runs(self.script("scripts/ci/step_times.py"), [*EVERY, "mind"], [], ["om-mind"])
        self.runs(self.edit(("  scripts:\n", STEP + "  scripts:\n")), [*EVERY, "mind"], [], ["om-mind"])

    def test_a_script_that_only_its_test_runs_runs_no_crate(self):
        for path in ("scripts/ci/step_times.py", "scripts/ci/tests/test_step_times.py", "scripts/ci/tests/test_scope.py"):
            self.runs(self.script(path), EVERY)

    def test_a_script_that_decides_or_that_nothing_names_selects_everything(self):
        for path in ("scripts/ci/scope.py", "scripts/ci/tested.py", "scripts/ci/new.sh"):
            self.runs(self.script(path), ALL, [], CRATES, "true")

    def test_a_script_is_followed_through_the_scripts_that_name_it(self):
        self.put("scripts/ci/legs.sh", "#\n")
        self.put("scripts/ci/system_gate.sh", ". scripts/ci/legs.sh\n")
        self.commit()
        self.runs(self.script("scripts/ci/legs.sh"), [*EVERY, "system"], ["system"])
        # Two scripts that name each other, and that no step names, are not taken for known.
        self.put("scripts/ci/a.sh", "scripts/ci/b.sh\n")
        self.put("scripts/ci/b.sh", "scripts/ci/a.sh\n")
        self.runs(self.answer(), ALL, [], CRATES, "true")
        for user in ("scripts/bench/run.sh", "native/rt/run.sh"):
            self.put(user, "scripts/ci/step_times.py\n")
            self.commit()
            self.runs(self.script("scripts/ci/step_times.py"), ALL, [], CRATES, "true")
            self.git("reset", "-q", "--hard", "HEAD^1")

    CACHED = ["gate", "memory", "system", "mind", "code-c-family", "mlx-cpu"]

    def test_a_tested_change_runs_nothing_when_it_leaves_the_caches_as_they_are(self):
        self.runs(self.edit(("run: cargo clippy $EDGE", "run: cargo clippy  $EDGE"), tested=True), [], ["memory"])
        # A crate, its description, a document, and a dependency between two crates of the workspace.
        for tested, jobs in ((True, []), (False, [*EVERY, "system", "mlx-cpu"])):
            self.put("crates/om-server/src/lib.rs", "// x\n")
            self.put("crates/om-server/Cargo.toml", '[package]\nname = "om-server"\ndescription = "d"\n[dependencies]\n'
                     'om-core = { path = "../om-core" }\nom-mind = { path = "../om-mind" }\nserde = "1"\n')
            self.put("ONE_MIND.md", "x\n")
            self.put("Cargo.lock", Scope.LOCK.replace('["om-core", "serde"]', '["om-core", "om-mind", "serde"]'))
            self.assertEqual(self.answer(tested)["jobs"], jobs)

    def test_a_tested_change_of_what_comes_from_outside_runs_the_jobs_in_scope_that_keep_a_cache(self):
        self.put("crates/om-mind/Cargo.toml", '[package]\nname = "om-mind"\n[dependencies]\nsurrealdb = "2"\n[features]\na = []\n')
        self.put("third_party/geo/Cargo.toml", '[package]\nname = "surrealdb"\n')
        self.commit()
        mind = [job for job in self.CACHED if job in ("gate", "mind")]
        for path, text in (("Cargo.lock", Scope.LOCK.replace('"dd"', '"d2"')),
                           ("crates/om-mind/Cargo.toml", '[package]\nname = "om-mind"\n[dependencies]\nsurrealdb = { version = "2", features = ["kv"] }\n[features]\na = []\n'),
                           ("crates/om-mind/Cargo.toml", '[package]\nname = "om-mind"\n[dependencies]\nsurrealdb = "2"\n[features]\na = ["surrealdb/kv"]\n'),
                           ("third_party/geo/src/lib.rs", "x\n")):
            self.put(path, text)
            self.assertEqual(self.answer(tested=True)["jobs"], mind, path)

    def test_a_tested_change_that_asks_for_a_crate_of_the_workspace_in_a_feature_leaves_the_caches(self):
        # Pull request 233 did this, and main ran six jobs again for it (51691230157, 25 minutes).
        def manifest(crate, feature):
            return ('[package]\nname = "om-mind"\n[dependencies]\nsurrealdb = { version = "2", optional = true }\n'
                    f'{crate}\n[features]\nsurreal = [{feature}]\n')
        self.put("crates/om-mind/Cargo.toml", manifest("", '"dep:surrealdb"'))
        self.commit()
        core = 'om-core = { path = "../om-core", optional = true }'
        for crate, feature, jobs in ((core, '"dep:om-core", "dep:surrealdb"', []),
                                     (core, '"dep:om-core"', ["gate", "mind"]),
                                     (core, '"dep:om-core", "dep:surrealdb", "om-core/tls"', ["gate", "mind"]),
                                     (core, '"om-core", "dep:surrealdb"', ["gate", "mind"]),
                                     (core.replace("optional = true", 'features = ["tls"]'), '"dep:surrealdb"', ["gate", "mind"]),
                                     (core.replace("optional = true", "default-features = false"), '"dep:surrealdb"', ["gate", "mind"])):
            self.put("crates/om-mind/Cargo.toml", manifest(crate, feature))
            self.assertEqual(self.answer(tested=True)["jobs"], jobs, (crate, feature))

    def test_a_tested_change_of_a_dependency_for_one_platform_runs_the_jobs_that_keep_a_cache(self):
        def manifest(rustix):
            return f'[package]\nname = "om-mind"\n[dependencies]\nsurrealdb = "2"\n[target.\'cfg(unix)\'.dependencies]\nrustix = {rustix}\n'
        self.put("crates/om-mind/Cargo.toml", manifest('"1"'))
        self.commit()
        self.put("crates/om-mind/Cargo.toml", manifest('{ version = "1", features = ["fs"] }'))
        self.assertEqual(self.answer(tested=True)["jobs"], ["gate", "mind"])

    def test_a_tested_change_of_a_jobs_cache_key_runs_that_job(self):
        for old, new, jobs in (('      CARGO_PROFILE_DEV_DEBUG: "0"\n      # om-mind with', '      CARGO_PROFILE_DEV_DEBUG: "1"\n      # om-mind with', ["mind"]),
                               ("          key: geo-${{", "          key: g-${{", ["mind"]),
                               ("    timeout-minutes: 60\n    env:\n      # The patched", "    timeout-minutes: 61\n    env:\n      # The patched", []),
                               ("jobs:\n  scope:\n", "env:\n  CARGO_TERM_COLOR: never\njobs:\n  scope:\n", self.CACHED),
                               ("  pull_request:\n", "  pull_request:\n    branches: [main]\n", [])):
            self.assertEqual(self.edit((old, new), tested=True)["jobs"], jobs, new)

    def test_tested_goes_with_a_base(self):
        r, out = self.run_script("--full", "--tested")
        self.assertEqual((r.returncode, out), (2, {}))


if __name__ == "__main__":
    unittest.main()
