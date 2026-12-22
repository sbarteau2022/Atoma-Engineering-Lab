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

    def test_what_no_rule_names_selects_everything(self):
        for path in ("Cargo.lock", ".github/workflows/gate.yml", "scripts/ci/scope.py", "new-place/file"):
            crates, out = self.scope(path)
            self.assertEqual((crates, out["full"]), (sorted(CRATES), "true"), path)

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
