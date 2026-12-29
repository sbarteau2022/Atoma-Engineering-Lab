#!/usr/bin/env python3
"""Checks of native/rt/tests/run_tests.sh with a stand-in for the compiler.

The script decides whether the C++ engine's own suites pass, and it builds them side by side (ONE_MIND §3.3.1,
Result 16). Each check here runs it with a `CXX` that writes down how it was called and makes, in place of a test
program, one that says its name and ends as told. So what is held is the script: which suites run and in what order,
that each file is built once for one set of flags, that no suite loses its sanitizers, that an optimized one asks for
the C++ library's own checks, that nothing that failed to build, to link or to run is a pass, whatever another run left
or does in the same directory, and that a run that is stopped stops its compilers. No real compiler is used: whether
the suites pass is the job `native`. What the script does on macOS and with MLX's CUDA library is read from its calls
with a stand-in for `uname`: no job of the gate builds those.

Provenance: written in this repository (2026-12-25), with Result 16. Consumer: the CI gate (.github/workflows/gate.yml).
Usage: python3 -I -B scripts/ci/tests/test_engine_suites.py
"""
import os, pathlib, re, shlex, shutil, signal, subprocess, tempfile, time, unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "native/rt/tests/run_tests.sh"
SANITIZED = "-fsanitize=address,undefined"
ALWAYS = {SANITIZED, "-fno-sanitize-recover=all", "-Wall", "-Wextra", "-Werror", "-DRT_TESTING"}

# Called with -c for one file it leaves an object, called without it leaves a program. $SI/fail-<name> makes the call
# for that file or program fail, after writing the output as a compiler that is killed may. Every call appends one line
# to $SI/calls when it begins and one when it ends, and a program one when it runs.
CXX = r'''#!/usr/bin/env bash
out= src= prev=
for a in "$@"; do
  [ "$prev" = -o ] && out=$a
  case "$a" in *.cpp|*.mm) src=$a ;; esac
  prev=$a
done
printf -v line ' %q' "$@"
echo "start$line" >>"$SI/calls"
if [ -n "$src" ]; then
  what=${src##*/}
  what=${what%.*}
  [ "$what" != "${SLOW_FILE:-}" ] || sleep 1
  sleep "${SLOW:-0.01}"
else
  what=link-${out##*/}
fi
echo "stand-in for $what" >"$out"
rc=0
if [ -f "$SI/fail-$what" ]; then
  echo "error: $what" >&2
  rc=1
elif [ -z "$src" ]; then
  me=${out##*/}
  printf '#!/usr/bin/env bash\necho "run %s $*" >>"$SI/calls"\n[ ! -f "$SI/red-%s" ]\n' "$me" "$me" >"$out"
  chmod +x "$out"
fi
echo "end $what" >>"$SI/calls"
exit "$rc"
'''


class Suites(unittest.TestCase):
    def setUp(self):
        self.dir = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir)
        (self.dir / "cxx").write_text(CXX)
        (self.dir / "cxx").chmod(0o755)
        root = self.dir / "mlx root"  # a path with a space in it
        (root / "include/mlx").mkdir(parents=True)
        (root / "lib").mkdir()
        (root / "include/mlx/mlx.h").touch()
        for lib in ("libmlx.so", "libmlx.dylib"):
            (root / "lib" / lib).touch()
        self.mlx = root

    def env(self, **env):
        clean = {k: v for k, v in os.environ.items() if not k.startswith("OM_MLX") and k not in ("JOBS", "UNOPTIMIZED")}
        ours = {"SI": self.dir, "CXX": self.dir / "cxx", "JOBS": 4, "OUT_DIR": self.dir / "out"}
        return clean | {k: str(v) for k, v in (ours | env).items()}

    def run_suites(self, *names, script=SCRIPT, **env):
        calls = self.dir / "calls"
        calls.write_text("")
        ran = subprocess.run([script, *names], env=self.env(**env), capture_output=True, text=True, timeout=120)
        self.calls = calls.read_text().splitlines()
        self.built = [shlex.split(c)[1:] for c in self.calls if c.startswith("start") and " -c " in c]
        self.linked = [shlex.split(c)[1:] for c in self.calls if c.startswith("start") and " -c " not in c]
        self.ran = [c.split()[1] for c in self.calls if c.startswith("run ")]
        self.heads = re.findall(r"^=== (test_\w+)$", ran.stdout, re.M)
        self.passes = re.findall(r"^  PASS (\w+)$", ran.stdout, re.M)
        self.fails = dict(re.findall(r"^  FAIL (\w+) \((.*)\)$", ran.stdout, re.M))
        self.assertIn(f"=== summary: {len(self.passes)} passed, {len(self.fails)} failed", ran.stdout + ran.stderr)
        self.assertEqual(ran.returncode != 0, bool(self.fails), ran.stdout + ran.stderr)
        return ran

    def begin(self, *names, **env):
        """Another run, with its own list of calls, in the same OUT_DIR; returns when its first compiler has begun."""
        other = self.dir / "other"
        other.mkdir()
        run = subprocess.Popen([SCRIPT, *names], env=self.env(SI=str(other), **env), stdout=subprocess.PIPE, text=True)
        self.addCleanup(lambda: (run.kill(), run.communicate()))
        for _ in range(1000):
            if (other / "calls").exists(): return run, other / "calls"
            time.sleep(0.01)
        self.fail("no compiler began in 10 s")

    def on(self, system):
        """The PATH with a `uname` that names another system."""
        there = self.dir / system
        there.mkdir()
        (there / "uname").write_text(f"#!/bin/sh\necho {system}\n")
        (there / "uname").chmod(0o755)
        return f"{there}:{os.environ['PATH']}"

    def everything(self):
        """All suites with MLX's, once for the tests that only read what was called."""
        if not hasattr(Suites, "whole"):
            self.run_suites(OM_MLX_ROOT=str(self.mlx))
            self.assertFalse(self.fails)
            Suites.whole = {k: getattr(self, k) for k in ("calls", "built", "linked", "ran", "heads", "passes")}
        vars(self).update(Suites.whole)

    def test_every_suite_is_built_and_run_once_in_the_order_of_the_list(self):
        self.everything()
        there = {p.stem for p in (ROOT / "native/rt/tests").glob("test_*.cpp")}
        gone = {"test_paged_sdpa",  # needs a real layer's tensors: run_paged_sdpa_tests.sh
                "test_mlx_cuda_rows"}  # needs MLX's CUDA library: test_what_the_cuda_library_builds
        if os.uname().sysname != "Darwin": gone |= {"test_paged_decode", "test_qmv_rows", "test_mlx_gdn_one"}  # need Metal
        self.assertEqual(set(self.ran), there - gone)
        self.assertEqual(self.ran, self.heads)
        self.assertEqual(self.ran, self.passes)
        self.assertEqual(len(self.ran), len(set(self.ran)))

    def test_a_file_is_built_once_for_one_set_of_flags(self):
        self.everything()
        calls = [tuple(c[:c.index("-c")] + [c[c.index("-c") + 1]]) for c in self.built]
        self.assertEqual(len(calls), len(set(calls)))
        engine = [c for c in calls if c[-1] == "native/rt/rt_engine.cpp"]
        self.assertEqual(len(engine), 2)  # without MLX's flags and with them

    def test_a_suite_is_linked_from_its_own_flags(self):
        # An object built with other flags than the suite's would be another program than the one tested before.
        self.everything()
        flags = {c[c.index("-o") + 1].removesuffix(".part"): c[:c.index("-c")] for c in self.built}
        for link in self.linked:
            objects = [a for a in link if a.endswith(".o")]
            self.assertTrue(objects)
            for o in objects:
                self.assertEqual(flags[o], link[:len(flags[o])], (link[-1], o))

    def test_no_suite_loses_the_sanitizers_or_the_library_checks(self):
        self.everything()
        for c in self.built + self.linked:
            if "test_paged_decode" in " ".join(c): continue  # the source's own build (Metal only)
            self.assertLessEqual(ALWAYS, set(c))
            if any(re.fullmatch(r"-O[^0]*", a) for a in c):
                self.assertIn("-D_GLIBCXX_ASSERTIONS", c)
                self.assertIn("-D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_FAST", c)
            self.assertFalse({"-DNDEBUG", "-w", "-Ofast", "-ffast-math"} & set(c))

    def test_the_suites_that_compute_are_optimized_and_no_other(self):
        self.everything()
        wanted = {f"test_{t}" for t in ("pmath", "fx", "fx_ops", "fx_attn", "fx_gdn", "fx_kernels", "mlx_exact_qmv",
                                        "mlx_fx_qmv", "mlx_fx_ops", "mlx_fx_attn", "mlx_fx_gdn")}
        optimized = lambda: {pathlib.Path(c[-1]).name for c in self.linked if "-O2" in c}
        self.assertEqual(optimized(), wanted)
        # As the nightly run builds them: only the two that were optimized from the start.
        self.run_suites(OM_MLX_ROOT=str(self.mlx), UNOPTIMIZED="1")
        self.assertFalse(self.fails)
        self.assertEqual(optimized(), {"test_fx_gdn", "test_fx_kernels"})
        self.assertFalse([c for c in self.built + self.linked if not ALWAYS <= set(c)])

    def test_the_nightly_run_builds_without_the_optimizer(self):
        # What the optimizer hides from the sanitizers is seen there or nowhere (ONE_MIND §3.3.1, Result 16).
        gate = (ROOT / ".github/workflows/gate.yml").read_text()
        job = re.search(r"(?ms)^  native:\n(.*?)^  \w+:\n", gate)[1]
        self.assertEqual(re.findall(r"^    env:\n(?:      #.*\n)*      UNOPTIMIZED: (.*)\n", job, re.M),
                         ["${{ (github.event_name == 'schedule' || github.event_name == 'workflow_dispatch') && '1' || '' }}"])
        self.assertEqual(job.count("UNOPTIMIZED"), 1)
        self.assertIn('"0 7 * * *"', gate)

    def test_suites_run_alone_after_every_compiler_has_ended(self):
        # The file begun first ends last.
        self.run_suites("test_engine", "test_fx", "test_pmath", SLOW_FILE="test_engine")
        self.assertFalse(self.fails)
        first = next(i for i, c in enumerate(self.calls) if c.startswith("run "))
        self.assertFalse([c for c in self.calls[first:] if c.startswith("start") and " -c " in c])
        open_calls = 0
        for c in self.calls:
            open_calls += c.startswith("start") - c.startswith("end")
            if c.startswith("run "): self.assertEqual(open_calls, 0)

    def test_no_more_compilers_at_a_time_than_asked(self):
        for jobs in (1, 3):
            self.run_suites("test_engine", "test_fx", "test_pmath", JOBS=str(jobs), SLOW="0.1")
            open_calls = most = 0
            for c in self.calls:
                open_calls += c.startswith("start") - c.startswith("end")
                most = max(most, open_calls)
            self.assertLessEqual(most, jobs)
            self.assertEqual(most > 1, jobs > 1)

    def test_a_file_that_does_not_compile_fails_every_suite_that_takes_it(self):
        everyone = ["test_sha256", "test_engine", "test_fx", "test_pools", "test_position"]
        self.run_suites(*everyone)
        self.assertEqual(self.passes, everyone)
        (self.dir / "fail-rt_sha256").touch()  # the objects and programs of the run above are still there
        ran = self.run_suites(*everyone)
        self.assertEqual(self.fails, {t: "build" for t in ("test_sha256", "test_engine", "test_pools")})
        self.assertIn("error: rt_sha256", ran.stdout)
        self.assertEqual(self.passes, ["test_fx", "test_position"])
        self.assertEqual(self.ran, self.passes)

    def test_a_suite_that_does_not_link_or_is_red_is_no_pass(self):
        three = ("test_pools", "test_fx", "test_sha256")
        self.run_suites(*three)
        (self.dir / "fail-link-test_pools").touch()
        (self.dir / "red-test_fx").touch()
        self.run_suites(*three)
        self.assertEqual(self.fails, {"test_pools": "build", "test_fx": "run"})
        self.assertEqual(self.passes, ["test_sha256"])

    def test_a_compiler_that_a_killed_run_left_makes_no_pass(self):
        # Its object comes while this run builds, where the file no longer compiles.
        run, _ = self.begin("test_sha256", SLOW="1")
        run.kill()
        (self.dir / "fail-rt_sha256").touch()
        self.run_suites("test_sha256", "test_fx", SLOW="1.5")
        self.assertEqual((self.fails, self.passes), ({"test_sha256": "build"}, ["test_fx"]))

    def test_two_runs_in_one_directory_keep_their_own_verdicts(self):
        run, _ = self.begin("test_sha256", "test_fx", SLOW="1")
        for what in ("fail-rt_sha256", "red-test_fx"): (self.dir / what).touch()
        self.run_suites("test_sha256", "test_fx", SLOW="0.5")
        self.assertEqual(self.fails, {"test_sha256": "build", "test_fx": "run"})
        out, _ = run.communicate(timeout=60)
        self.assertIn("summary: 2 passed, 0 failed", out)
        self.assertEqual({p.name for p in (self.dir / "out").iterdir()}, {"test_sha256", "test_fx"})  # and nothing else

    def test_a_run_that_is_stopped_stops_its_compilers(self):
        for how in (signal.SIGTERM, signal.SIGINT):
            run, calls = self.begin("test_engine", SLOW="1")
            run.send_signal(how)
            self.assertNotEqual(run.wait(timeout=20), 0)
            time.sleep(1.5)
            self.assertNotIn("end", calls.read_text(), how)
            shutil.rmtree(calls.parent)

    def test_a_suite_the_machine_cannot_run_is_named(self):
        there = {p.stem for p in (ROOT / "native/rt/tests").glob("test_*.cpp")} - {"test_paged_sdpa"}
        for n, (system, env) in enumerate([("Linux", {}), ("Linux", {"OM_MLX_ROOT": self.mlx}), ("Darwin", {"OM_MLX_ROOT": self.mlx}),
                                           ("Linux", {"OM_MLX_ROOT": self.mlx, "OM_MLX_DEVICE": "cuda"})]):
            shutil.rmtree(self.dir / system, ignore_errors=True)
            out = self.run_suites(PATH=self.on(system), OUT_DIR=self.dir / f"out{n}", **env).stdout
            note = " ".join(re.findall(r"^  MLX .*not run.*$", out, re.M))
            self.assertEqual(set(re.findall(r"test_\w+", note)), there - set(self.ran), (system, env))

    def test_what_macos_builds(self):
        self.run_suites(OM_MLX_ROOT=str(self.mlx), PATH=self.on("Darwin"))
        self.assertFalse(self.fails)
        self.assertLessEqual({"test_paged_decode", "test_qmv_rows", "test_mlx_gdn_one"}, set(self.ran))
        self.assertIn("run test_paged_decode --quick", self.calls)
        metal, = [c for c in self.built if c[c.index("-c") + 1].endswith(".mm")]
        self.assertIn("-fobjc-arc", metal)
        for link in self.linked:
            name = pathlib.Path(link[-1]).name
            self.assertEqual("Metal" in link, name == "test_substrate")
            mlx = name.startswith("test_mlx") or name in ("test_paged_decode", "test_qmv_rows")
            self.assertEqual({"-lmlx", "-lobjc", "Accelerate"} & set(link), {"-lmlx", "-lobjc", "Accelerate"} if mlx else set())
            self.assertFalse([a for a in link if a.startswith("-DRT_MLX_DEVICE")])
            self.assertEqual(SANITIZED in link, name != "test_paged_decode")

    def test_what_the_cuda_library_builds(self):
        self.run_suites(OM_MLX_ROOT=str(self.mlx), OM_MLX_DEVICE="cuda", PATH=self.on("Linux"))
        self.assertFalse(self.fails)
        self.assertEqual(self.ran.count("test_mlx_cuda_rows"), 1)
        for c in self.built + self.linked:
            mlx = "-DRT_HAVE_MLX_EXECUTOR" in c
            self.assertEqual("-DRT_MLX_DEVICE_CUDA" in c, mlx)
            self.assertIn("-fsanitize=undefined" if mlx else SANITIZED, c)  # its allocator does not run under ASan
            self.assertLessEqual(ALWAYS - {SANITIZED}, set(c))
            self.assertNotIn("-DRT_MLX_DEVICE_CPU", c)

    def test_a_file_that_is_not_there_and_a_changed_metal_text_are_named(self):
        tree = self.dir / "tree"
        shutil.copytree(ROOT / "native/rt", tree / "native/rt")
        script, rows = tree / "native/rt/tests/run_tests.sh", tree / "native/rt/rt_qmv_rows.h"
        (tree / "native/rt/rt_sha256.cpp").unlink()
        text = rows.read_text()
        body = text[text.index('    return R"METAL('):text.index(')METAL";') + len(')METAL";\n')]
        for changed in (text + body, text.replace(body, ""), text.replace(body, '    return R"METAL(\n)METAL";\n')):
            rows.write_text(changed)
            ran = self.run_suites("test_sha256", "test_qmv_rows_emulated", "test_fx", script=script)
            self.assertEqual(self.fails, {"test_sha256": "missing files", "test_qmv_rows_emulated": "body"})
            self.assertIn("missing: native/rt/rt_sha256.cpp", ran.stdout)
            self.assertEqual(self.passes, ["test_fx"])

    def test_what_cannot_be_built_is_named(self):
        ran = self.run_suites("test_nothing", "test_mlx_pmath", "test_sha256")
        self.assertEqual(self.fails, {"test_nothing": "unknown", "test_mlx_pmath": "OM_MLX_ROOT unset"})
        self.assertIn("MLX suites not run (OM_MLX_ROOT unset): test_paged_decode test_qmv_rows test_mlx_gdn_one test_mlx_model_executor", ran.stdout)
        self.assertEqual(self.passes, ["test_sha256"])

    def test_a_setting_that_says_nothing_is_refused(self):
        for jobs in ("0", "-1", "many"):
            ran = subprocess.run([SCRIPT, "test_sha256"], env=self.env(JOBS=jobs), capture_output=True, text=True, timeout=20)
            self.assertEqual(ran.returncode, 1)
            self.assertIn(f"JOBS={jobs}", ran.stderr)
        ran = subprocess.run([SCRIPT, "test_sha256"], env=self.env(UNOPTIMIZED="yes"), capture_output=True, text=True, timeout=20)
        self.assertEqual(ran.returncode, 1)
        self.assertIn("UNOPTIMIZED=yes", ran.stderr)


if __name__ == "__main__":
    unittest.main()
