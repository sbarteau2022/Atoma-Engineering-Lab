#!/usr/bin/env python3
"""Checks of scripts/ci/scope.py on scratch repositories, and of its crate map on this one.

Provenance: written in this repository (2026-12-22). Consumer: the CI gate (.github/workflows/gate.yml).
Usage: python3 -I -B scripts/ci/tests/test_scope.py
"""
import json, os, pathlib, subprocess, sys, tempfile, unittest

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


class Scope(unittest.TestCase):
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
                 '// "../../evidence/quiet/x"\n')
        self.commit()
        for path, want in (("evidence/m1/runs/7/log.bin", True), ("evidence/quiet/x/y", False),
                           ("native/rt/a.cpp", True), ("crates/om-bench/tests/shared/mod.rs", True),
                           ("crates/om-bench/src/lib.rs", False)):
            self.assertEqual("om-mind" in self.scope(path)[0], want, path)

    def test_a_patched_package_touches_the_crates_that_reach_it(self):
        self.put("Cargo.lock", self.LOCK)
        self.put("third_party/surrealdb-2.0.0/Cargo.toml", '[package]\nname = "surrealdb"\n')
        self.commit()
        self.assertEqual(self.scope("third_party/surrealdb-2.0.0/src/lib.rs")[0], ["om-mind"])

    def test_what_no_rule_names_selects_everything(self):
        for path in ("Cargo.lock", ".github/workflows/gate.yml", "scripts/ci/scope.py", "new-place/file"):
            crates, out = self.scope(path)
            self.assertEqual((crates, out["full"]), (sorted(CRATES), "true"), path)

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


if __name__ == "__main__":
    unittest.main()
