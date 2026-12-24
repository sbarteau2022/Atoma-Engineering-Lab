#!/usr/bin/env python3
"""Checks of scripts/ci/root_tests.sh with stand-ins for cargo, sudo and the test programs.

The script decides whether the root-only cases count: it fails when a test fails as root, when a case still says
`NOT CHECKED (not root)`, and when a test program ran nothing. Until the review of its last fixes (2026-12-24)
nothing in the repository held any of that. Each check here runs a byte-identical copy of the script in a scratch
repository, with a `cargo` that reports stand-in test programs and a `sudo` that writes down what it was asked.
No real cargo, no real sudo and no root are used: what a real test program prints as root is the gate's own step.

Provenance: written in this repository (2026-12-24), after the stand-ins of the review. Consumer: the CI gate
(.github/workflows/gate.yml).
Usage: python3 -I -B scripts/ci/tests/test_root_tests.py
"""
import os, pathlib, shutil, stat, subprocess, tempfile, unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/ci/root_tests.sh"
CRATES = ("om-jail", "om-private", "om-harness", "om-server", "om-harness-model")

CARGO = r'''#!/usr/bin/env bash
printf 'cargo' >>"$SI/cargo.log"; printf ' %q' "$@" >>"$SI/cargo.log"; printf '\n' >>"$SI/cargo.log"
case "$1" in
  metadata)
    [ -f "$SI/metadata.rc" ] && { echo "stand-in cargo: the lock is out of date" >&2; exit "$(cat "$SI/metadata.rc")"; }
    printf '{"target_directory": "%s"}\n' "$SI/target" ;;
  test)
    prev=
    for a in "$@"; do
      if [ "$prev" = --package ] || [ "$prev" = -p ]; then
        [ -f "$SI/progs.$a" ] && while IFS=$'\t' read -r p kind target; do
          printf '{"reason":"compiler-artifact","manifest_path":"/repo/crates/%s/Cargo.toml","target":{"kind":["%s"],"name":"%s"},"profile":{"test":true},"executable":"%s"}\n' "$a" "$kind" "$target" "$p"
        done <"$SI/progs.$a"
      fi
      prev=$a
    done
    printf '{"reason":"compiler-artifact","profile":{"test":false},"executable":"/nonexistent/not-a-test"}\n'
    [ -f "$SI/test.rc" ] && exit "$(cat "$SI/test.rc")"
    exit 0 ;;
  build) exit 0 ;;
  *) echo "stand-in cargo: unexpected $*" >&2; exit 99 ;;
esac
'''

SUDO = r'''#!/usr/bin/env bash
printf 'sudo' >>"$SI/sudo.log"; printf ' %q' "$@" >>"$SI/sudo.log"; printf '\n' >>"$SI/sudo.log"
[ "$1" = -n ] && shift
case "$1" in
  true) [ -f "$SI/sudo_true.rc" ] && exit "$(cat "$SI/sudo_true.rc")"; exit 0 ;;
  find) [ -f "$SI/find.out" ] && cat "$SI/find.out"; [ -f "$SI/find.rc" ] && exit "$(cat "$SI/find.rc")"; exit 0 ;;
  chown) [ -f "$SI/chown.rc" ] && exit "$(cat "$SI/chown.rc")"; exit 0 ;;
  env) shift; exec /usr/bin/env -i "SI=$SI" "$@" ;;
  *) echo "stand-in sudo: unexpected $*" >&2; exit 98 ;;
esac
'''

# Who the script is told it runs as, whoever runs this check: uid 0 (it starts the programs itself) or an ordinary
# user (it takes the branch that calls sudo).
ID = r'''#!/usr/bin/env bash
case "$*" in
  -u|-g) echo @UID@ ;;
  -un) echo someone ;;
  *) exec /usr/bin/id "$@" ;;
esac
'''

PROGRAM = r'''#!/usr/bin/env bash
me=$0
if [ "$1" = --list ]; then
  if [ -n "${2:-}" ]; then grep -F -- "$2" "$me.list" || true; else cat "$me.list"; fi
  exit 0
fi
printf '%s' "$me" >>"$SI/ran.log"; printf ' %q' "$@" >>"$SI/ran.log"; printf '\n' >>"$SI/ran.log"
cat >/dev/null
cat "$me.out"
[ -f "$me.rc" ] && exit "$(cat "$me.rc")"
exit 0
'''

# Every filter the script gives a crate's programs names one of these, so a plain run finds a test for each.
LISTED = "private::a: test\nauth_log::b: test\nexecutor::the_second_jail_has_its_own_identity: test\n" \
         "run_folder::c: test\nshell_jail::d: test\nwork_plans::a_step_of_a_plan: test\nkit::e: test\n"
PASSED = "test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s\n"


class RootTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.si = pathlib.Path(self.tmp.name)
        for d in ("repo/scripts/ci", "target", "tmp", "home", "bin", "as-root", "as-user", "progs"):
            (self.si / d).mkdir(parents=True)
        for crate in CRATES:
            (self.si / "repo/crates" / crate).mkdir(parents=True)
        shutil.copyfile(SCRIPT, self.si / "repo/scripts/ci/root_tests.sh")
        for where, text in (("bin/cargo", CARGO), ("bin/sudo", SUDO), ("as-root/id", ID.replace("@UID@", "0")),
                            ("as-user/id", ID.replace("@UID@", "12345"))):
            self.executable(self.si / where, text)
        self.programs = {crate: self.program(crate, crate + "-suite", kind="lib" if crate == "om-server" else "test")
                         for crate in CRATES}

    def executable(self, path, text):
        path.write_text(text)
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    def program(self, crate, name, said="", result=PASSED, kind="test", target="suite"):
        path = self.si / "progs" / name
        self.executable(path, PROGRAM)
        path.with_name(name + ".list").write_text(LISTED)
        self.says(path, said, result)
        with open(self.si / f"progs.{crate}", "a") as f:
            f.write(f"{path}\t{kind}\t{target}\n")
        return path

    def says(self, program, said, result=PASSED):
        program.with_name(program.name + ".out").write_bytes(said.encode() + b"\n" + result.encode())

    def go(self, user=False, crates=None, stdout=subprocess.PIPE, **more):
        path = f"{self.si}/{'as-user' if user else 'as-root'}:{self.si}/bin:/usr/bin:/bin"
        env = {"PATH": path, "HOME": f"{self.si}/home", "TMPDIR": f"{self.si}/tmp", "SI": str(self.si)} | more
        if crates is not None:
            env["CRATES"] = crates
        done = subprocess.run(["bash", str(self.si / "repo/scripts/ci/root_tests.sh")], env=env, text=True,
                              stdin=subprocess.DEVNULL, stdout=stdout, stderr=subprocess.PIPE)
        return done.returncode, done.stdout or "", done.stderr

    def log(self, name):
        path = self.si / name
        return path.read_text() if path.exists() else ""

    def left(self):
        return sorted(p.name for p in (self.si / "tmp").iterdir())

    def test_a_run_where_every_program_passes_ends_well_and_leaves_no_file(self):
        code, out, err = self.go()
        self.assertEqual((code, err), (0, ""), out)
        self.assertIn("5 test programs with 15 tests passed as root", out)
        self.assertEqual(len(self.log("ran.log").splitlines()), len(CRATES))
        self.assertEqual(self.left(), [])
        self.assertEqual(self.log("sudo.log"), "", "already root: sudo is not called")

    def test_a_case_not_checked_for_not_being_root_fails_the_run(self):
        self.says(self.programs["om-jail"], "NOT CHECKED (not root): a folder of another account")
        code, out, _ = self.go()
        self.assertEqual(code, 1, out)
        self.assertIn("FAILED: om-jail om-jail-suite did not check a case as root", out)
        # The same line after a zero byte: grep takes such a log for a binary file unless told to read it as text.
        self.says(self.programs["om-jail"], "\0\nNOT CHECKED (not root): a folder of another account")
        code, out, _ = self.go()
        self.assertEqual(code, 1, "a zero byte in the log hid the line")
        # Not for another reason: a grep that names a binary file on standard output would end the run 1 too.
        self.assertIn("FAILED: om-jail om-jail-suite did not check a case as root", out)

    def test_a_line_without_a_kind_or_with_an_unknown_kind_fails_the_run(self):
        for line, said in (("NOT CHECKED: the older form", "says NOT CHECKED without a kind"),
                           ("NOT CHECKED [not root] other brackets", "says NOT CHECKED without a kind"),
                           ("NOT CHECKED (weather): rain", "for a reason this script does not know (weather)")):
            self.says(self.programs["om-server"], line)
            code, out, _ = self.go()
            self.assertEqual(code, 1, line)
            self.assertIn(said, out)

    def test_the_other_kinds_are_listed_and_only_kind_root_gives_no_warning(self):
        self.says(self.programs["om-jail"], "NOT CHECKED (root): a\nNOT CHECKED (kernel): b\n"
                                             "NOT CHECKED (machine): c, with a comma\nNOT CHECKED (tool): d")
        code, out, _ = self.go(GITHUB_ACTIONS="true")
        self.assertEqual(code, 0, out)
        self.assertIn("cases this run did NOT show (4 lines", out)
        warned = [line for line in out.splitlines() if line.startswith("::warning")]
        self.assertEqual(len(warned), 3, warned)
        self.assertFalse(any("(root)" in line.split("::")[1] for line in warned), warned)
        self.assertFalse(any("," in line.split("::")[1] for line in warned), "a comma ends a warning's title")
        code, out, _ = self.go()
        self.assertEqual((code, [l for l in out.splitlines() if l.startswith("::warning")]), (0, []))

    def test_a_program_that_fails_ran_nothing_or_left_a_test_out_fails_the_run(self):
        program = self.programs["om-harness"]
        program.with_name(program.name + ".rc").write_text("101")
        code, out, _ = self.go()
        self.assertEqual(code, 1)
        self.assertIn("FAILED as root (exit 101): om-harness om-harness-suite", out)
        program.with_name(program.name + ".rc").unlink()
        for result, said in ((PASSED.replace("3 passed", "0 passed"), "ran no test"),
                             (PASSED.replace("0 ignored", "1 ignored"), "left 1 tests out (ignored)")):
            self.says(program, "", result)
            code, out, _ = self.go()
            self.assertEqual(code, 1, said)
            self.assertIn(said, out)
        # A filter that names no test, and a program that holds none.
        self.says(program, "")
        program.with_name(program.name + ".list").write_text("other::test: test\n")
        code, out, _ = self.go()
        self.assertEqual(code, 1)
        self.assertIn("has no test for the filter executor::the_second_jail_has_its_own_identity", out)
        jail = self.programs["om-jail"]
        jail.with_name(jail.name + ".list").write_text("")
        code, out, _ = self.go(crates='["om-jail"]')
        self.assertEqual(code, 1)
        self.assertIn("om-jail om-jail-suite holds no test", out)

    def test_crates_names_what_runs_and_anything_but_a_list_of_names_is_refused(self):
        code, out, _ = self.go(crates='["om-jail"]')
        self.assertEqual(code, 0, out)
        self.assertEqual([line.split()[0] for line in self.log("ran.log").splitlines()],
                         [str(self.programs["om-jail"])])
        (self.si / "ran.log").unlink()
        for nothing in ("[]", '["om-ir"]', '["Om-Jail"]'):
            code, out, _ = self.go(crates=nothing)
            self.assertEqual(code, 0, nothing)
            self.assertIn("nothing to run", out)
        for refused in ("om-jail", '"om-jail"', "{}", "[1]", '["om-jail", 1]', "null", " ", "['om-jail']"):
            code, out, err = self.go(crates=refused)
            self.assertEqual(code, 2, refused)
            self.assertIn("root_tests: CRATES", err)
        self.assertEqual(self.log("ran.log"), "", "a refused or empty scope ran a program")
        (self.si / "progs.om-server").write_text("")
        code, out, _ = self.go(crates='["om-server"]')
        self.assertEqual(code, 1)
        self.assertIn("cargo built no test program", out)

    def test_the_programs_come_from_one_build_with_the_packages_the_caller_named(self):
        # Targets of the five crates that the script does not run: a test file of another name, a binary's unit
        # tests, and the unit tests of a crate of which only one test file is run.
        for crate, kind, target in (("om-server", "test", "contract"), ("om-harness", "lib", "om_harness"),
                                    ("om-harness", "test", "other"), ("om-harness-model", "bin", "suite")):
            self.program(crate, f"{crate}-{kind}-{target}", kind=kind, target=target)
        self.program("om-ir", "om-ir-suite")
        self.program("om-jail", "om-jail-unit", kind="lib", target="om_jail")
        wanted = sorted([str(p) for p in self.programs.values()] + [f"{self.si}/progs/om-jail-unit"])

        def builds_and_runs(**more):
            code, out, _ = self.go(**more)
            self.assertEqual(code, 0, out)
            tests = [line.split()[1:] for line in self.log("cargo.log").splitlines() if line.startswith("cargo test ")]
            ran = sorted(line.split()[0] for line in self.log("ran.log").splitlines())
            for name in ("cargo.log", "ran.log"):
                (self.si / name).unlink()
            return tests, ran

        head = ["test", "--locked", "--no-run", "--message-format=json"]
        named = " ".join(f"-p {crate}" for crate in ("om-ir", *CRATES))
        self.assertEqual(builds_and_runs(PACKAGES=named), ([head + named.split()], wanted))
        self.assertEqual(builds_and_runs(),
                         ([head + " ".join(f"--package {crate}" for crate in CRATES).split()], wanted))
        # A crate in scope that the caller's list leaves out is built with it and run: the gate's list has none of
        # them when only the gate's own steps changed.
        for left in ((), CRATES[:1], CRATES[1:]):
            named = " ".join(f"-p {crate}" for crate in ("om-ir", *left))
            added = " ".join(f"--package {crate}" for crate in CRATES if crate not in left)
            self.assertEqual(builds_and_runs(PACKAGES=named), ([head + f"{named} {added}".split()], wanted))

    def test_a_build_that_fails_ends_the_run_with_cargos_status_and_runs_nothing(self):
        (self.si / "test.rc").write_text("101")
        code, _, err = self.go()
        self.assertEqual((code, self.log("ran.log"), self.left()), (101, "", []), err)

    def test_a_cargo_that_cannot_read_the_workspace_ends_the_run_with_its_own_status(self):
        (self.si / "metadata.rc").write_text("101")
        code, out, err = self.go()
        self.assertEqual(code, 101, err)
        self.assertNotIn("Traceback", err)
        self.assertEqual(self.left(), [])

    def test_an_ordinary_user_runs_the_programs_through_sudo_with_the_settings_a_build_reads(self):
        code, out, _ = self.go(user=True, CARGO_NET_OFFLINE="true", RUSTFLAGS="-Dwarnings", OM_MLX_ROOT="/mlx",
                               UNRELATED="x")
        self.assertEqual(code, 0, out)
        runs = [line for line in self.log("sudo.log").splitlines() if line.startswith("sudo -n env ")]
        self.assertEqual(len(runs), len(CRATES), runs)
        for name in ("CARGO_NET_OFFLINE=true", "RUSTFLAGS=-Dwarnings", "OM_MLX_ROOT=/mlx",
                     f"CARGO_TARGET_DIR={self.si}/target"):
            self.assertIn(name, runs[0])
        self.assertNotIn("UNRELATED", runs[0])
        # Nothing of root's under the target directory: nothing is handed back and nothing is said.
        self.assertNotIn("chown", self.log("sudo.log"))
        self.assertNotIn("root wrote", out)
        (self.si / "sudo_true.rc").write_text("1")
        code, out, _ = self.go(user=True)
        self.assertEqual(code, 1)
        self.assertIn("sudo -n is refused", out)
        self.assertEqual(self.left(), [])

    def test_what_root_wrote_is_handed_back_however_the_run_ends_and_what_is_said_is_what_happened(self):
        def chowns():
            calls = [line for line in self.log("sudo.log").splitlines() if line.startswith("sudo -n chown ")]
            (self.si / "sudo.log").write_text("")
            return len(calls)
        (self.si / "find.out").write_text("a\nb\n")
        code, out, _ = self.go(user=True)
        self.assertEqual((code, chowns()), (0, 1), out)
        self.assertIn("root wrote 2 files under", out)
        self.assertIn("handed back to someone", out)
        # A test that fails still hands back, and the run still fails.
        program = self.programs["om-jail"]
        program.with_name(program.name + ".rc").write_text("101")
        code, out, _ = self.go(user=True)
        self.assertEqual((code, chowns()), (1, 1), out)
        program.with_name(program.name + ".rc").unlink()
        # find ends with an error: still handed back, and the count is not made up.
        (self.si / "find.rc").write_text("1")
        code, out, _ = self.go(user=True)
        self.assertEqual((code, chowns()), (0, 1), out)
        self.assertIn("could not be counted (find failed); handed back to someone", out)
        self.assertNotIn(" files under", out)
        self.assertEqual(self.left(), [])
        (self.si / "find.rc").unlink()
        # chown fails: said so, and not said to be handed back.
        (self.si / "chown.rc").write_text("1")
        code, out, _ = self.go(user=True)
        self.assertEqual(chowns(), 1)
        self.assertIn("could NOT hand it back to someone", out)
        self.assertNotIn("; handed back", out)
        (self.si / "chown.rc").unlink()
        # The reader of the script's output has left: the trap still hands back and removes its files.
        read, write = os.pipe()
        os.close(read)
        try:
            code, _, _ = self.go(user=True, stdout=write)
        finally:
            os.close(write)
        self.assertEqual(chowns(), 1, "a standard output that is gone ended the trap before it handed back")
        self.assertEqual(self.left(), [])


if __name__ == "__main__":
    unittest.main()
