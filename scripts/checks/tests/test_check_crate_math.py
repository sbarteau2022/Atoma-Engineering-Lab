#!/usr/bin/env python3
"""Tests of scripts/checks/check_crate_math.py: what counts as a float line, and what is not read.

  python3 -I -B scripts/checks/tests/test_check_crate_math.py

Provenance: written in this repository (2026-12-27). Consumer: the scripts job of the CI gate.
"""

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve()
spec = importlib.util.spec_from_file_location("ccm", HERE.parents[1] / "check_crate_math.py")
ccm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ccm)


class Floats(unittest.TestCase):
    def found(self, text, allowed=()):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "src"
            src.mkdir()
            (src / "lib.rs").write_text(ccm.LINT + "\n" + text)
            return ccm.check(src, set(allowed))

    def test_each_form_of_a_float_is_found_with_its_line(self):
        for line in ["let x = a as f64;", "let x = 1.5;", "let x = 1e-6;", "let x = 2f32;", "let x = 1_0.0;",
                     "fn a(x: &f32) {}", "x.map(f64::sqrt)", "let x = 1_f64;",
                     "let x = 1. / 3.;", "let x: f16 = y;", "let x = 1f128;"]:
            bad = self.found("fn a() {}\n" + line + "\n")
            self.assertEqual(len(bad), 1, line)
            self.assertIn("src/lib.rs:3:", bad[0])

    def test_whole_numbers_and_names_are_not_floats(self):
        for line in ["let x = 0..5;", "let x = 0xe5;", "t.0.1", "let f32_bits = 0;", "x.0 .1", "let x = 1u64;", "1.max(2)", "t.0."]:
            self.assertEqual(self.found(line + "\n"), [], line)

    def test_comments_strings_and_unit_tests_are_not_read_and_lines_still_count(self):
        text = ('// f32\n/* f64\n1.5 */\nlet s = "f32 // {";\nlet c = \'"\';\nlet r = r#"1.5"#;\n'
                "#[cfg(test)]\npub(in crate::a) mod tests {\n fn a() { let x = 1.5; }\n}\nlet y = 2.5;\n")
        self.assertEqual([b.split(": ")[0] for b in self.found(text)], ["src/lib.rs:12"])

    def test_a_unit_test_module_in_its_own_file_is_not_read_and_its_neighbours_are(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "src"
            (src / "a/b").mkdir(parents=True)
            (src / "lib.rs").write_text(ccm.LINT + "\nmod a;\n// #[cfg(test)] mod c;\n")
            (src / "a.rs").write_text("#[cfg(test)]\nmod b;\nmod c;\n")
            for name in ["a/b.rs", "a/b/x.rs", "a/c.rs", "b.rs", "c.rs"]:
                (src / name).write_text("let x = 1.5;\n")
            self.assertEqual([b.split(":")[0] for b in ccm.check(src, set())], ["src/a/c.rs", "src/b.rs", "src/c.rs"])

    def test_a_file_that_is_shipped_too_is_read(self):
        for lib in ["#[cfg(test)] mod m;\n#[cfg(not(test))] mod m;\n", "mod m;\nmod inner { #[cfg(test)] mod m; }\n"]:
            with tempfile.TemporaryDirectory() as d:
                src = Path(d) / "src"
                src.mkdir()
                (src / "lib.rs").write_text(ccm.LINT + "\n" + lib)
                (src / "m.rs").write_text("let x = 1.5;\n")
                self.assertEqual([b.split(":")[0] for b in ccm.check(src, set())], ["src/m.rs"], lib)

    def test_a_named_line_passes_and_a_name_without_its_line_fails(self):
        self.assertEqual(self.found("let x = 1.5;\n", ["let x = 1.5;"]), [])
        self.assertEqual(len(self.found("\n", ["let x = 1.5;"])), 1)

    def test_code_out_of_sight_is_refused(self):
        for line in ['include!("../x.rs");', '#[path = "../x.rs"] mod x;', "#[allow(clippy::float_arithmetic)]"]:
            self.assertEqual(len(self.found(line + "\n")), 1, line)
        # A test module in a file of tests/ is no code of the crate; the same line outside a test is.
        self.assertEqual(self.found('#[cfg(test)]\n#[path = "../tests/x.rs"]\nmod x;\n'), [])
        self.assertEqual(len(self.found('#[cfg(test)]\nmod y {}\n#[path = "../x.rs"]\nmod x;\n')), 1)

    def test_the_command_reads_every_folder_and_fails_by_name(self):
        with tempfile.TemporaryDirectory() as d:
            root, src = Path(d), Path(d) / "crates/om-a/src"
            (src / "deep").mkdir(parents=True)
            (src.parent / "Cargo.toml").write_text("")
            (src / "lib.rs").write_text(ccm.LINT + "\n")
            listed = root / "list.toml"

            def run(text):
                listed.write_text(text)
                done = subprocess.run([sys.executable, ccm.__file__, "--root", d, "--list", listed], capture_output=True, text=True)
                return done.returncode, done.stdout

            self.assertEqual(run("[om-a]\n"), (0, "crate math OK: 1 of 1 crates certified\n"))
            code, said = run("[om-a]\n[om-b]\n")
            self.assertTrue(code == 1 and "om-b: listed but is not a crate" in said, said)
            (src / "deep/x.rs").write_text("let x = 1.5;\n")
            code, said = run("[om-a]\n")
            self.assertTrue(code == 1 and "om-a: src/deep/x.rs:1:" in said, said)
            (src / "deep/x.rs").unlink()
            (src / "lib.rs").write_text("\n")
            code, said = run("[om-a]\n")
            self.assertTrue(code == 1 and "a certified crate states" in said, said)


if __name__ == "__main__":
    unittest.main()
