"""Tests of our side of PR-MLX-2 (the runner, src/mlx2.rs with files/) against the judge
(scripts/verify/pr_mlx2.py), and of the stand-in's weights digest. Review part 6 of
evidence/review/mlx-executor-R15.txt.

Provenance: ours, written for this repository by the runner's reviewer. All logits here are
CONSTRUCTED (files/examples/constructed_run.rs); no figure from this file is a result.

Run from the worktree root, with cargo on the path (offline; it builds files/ only, no MLX):
  python3 -B -m unittest sandbox/mlx-executor/parity/test_mlx2_runner.py
"""
import importlib.util
import json
import os
import shutil
import struct
import subprocess
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
FILES = os.path.join(HERE, "files")
JUDGE = os.path.join(TOP, "scripts", "verify", "pr_mlx2.py")
JUDGE_3 = os.path.join(TOP, "scripts", "verify", "pr_mlx3_judge.py")
CASES_3 = os.path.join(TOP, "evidence", "m1", "mlx3", "cases-mlx3.txt")
DIGEST = os.path.join(HERE, "weights_digest.py")
CRATE = "sandbox-mlx-executor-parity-files"


def load(path, name, text=None):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    if text is None:
        spec.loader.exec_module(mod)
    else:
        exec(compile(text, path, "exec"), mod.__dict__)
    return mod


def get(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def cargo(args, cwd, target=None):
    env = dict(os.environ)
    if target is not None:
        env["CARGO_TARGET_DIR"] = target
    return subprocess.run(["cargo"] + args, cwd=cwd, capture_output=True, text=True, env=env)


def cases_file(g, path):
    """A case file the judge's read_cases accepts: the named ids digest, the new cases of the
    lengths the block fixes, constructed ids."""
    lines = ["PR-MLX-2 cases", "source_reference_sha256 " + "0" * 64, "source_ids_sha256 " + g.IDS_SHA256]
    for i, name in enumerate(g.CASES):
        n = g.NEW[name][1] - g.NEW[name][0] if name in g.NEW else 3 + i
        lines += ["case " + name, "ids %d %s" % (n, " ".join(str((7 * k + i) % 50) for k in range(n))), "end"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def safetensors(tensors):
    """(name, dtype, shape, data) in the order given, as om-discover's test writes them."""
    header, data = {}, b""
    for name, dtype, shape, raw in tensors:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    text = json.dumps(header, separators=(",", ":")).encode()
    return struct.pack("<Q", len(text)) + text + data


A = ("a.weight", "F16", [1, 2], bytes([1, 2, 3, 4]))
B = ("b.weight", "U32", [2], bytes(range(5, 13)))
# crates/om-discover/tests/digest.rs, the_digest_of_a_known_checkpoint_is_the_value_the_scheme_gives
KNOWN = "c88f622f6cfb789bb8d95ccbfed6513ffbe095b4b16305b2dba0238a5b05789c"


def digest_scenarios(w):
    """What weights_digest gives or refuses on the fixtures of om-discover's own test."""
    out = {}
    with tempfile.TemporaryDirectory() as root:
        def ckpt(name, files):
            d = os.path.join(root, name)
            os.makedirs(d)
            for fname, tensors in files.items():
                with open(os.path.join(d, fname), "wb") as f:
                    f.write(safetensors(tensors))
            try:
                return w.weights_digest(d)
            except w.Refused:
                return "refused"
        out["known"] = ckpt("known", {"model.safetensors": [B, A]})
        out["ab"] = ckpt("ab", {"model.safetensors": [A, B]})
        out["split"] = ckpt("split", {"model-00001-of-00002.safetensors": [B], "model-00002-of-00002.safetensors": [A]})
        out["twice"] = ckpt("twice", {"x.safetensors": [A], "y.safetensors": [A]})
        out["empty"] = ckpt("empty", {})
        out["byte"] = ckpt("byte", {"model.safetensors": [B, (A[0], A[1], A[2], bytes([1, 2, 3, 5]))]})
    return out


DIGEST_EXPECTED = {"known": KNOWN, "ab": KNOWN, "split": KNOWN, "twice": "refused", "empty": "refused"}


class StandinDigest(unittest.TestCase):
    def test_the_digest_is_om_discovers_known_value_and_refuses_what_it_refuses(self):
        got = digest_scenarios(load(DIGEST, "weights_digest"))
        for k, v in DIGEST_EXPECTED.items():
            self.assertEqual(got[k], v, k)
        self.assertNotIn(got["byte"], (KNOWN, "refused"))

    def test_the_old_standin_judgements_are_refused_by_the_verdict(self):
        g = load(JUDGE, "pr_mlx2")
        d = os.path.join(TOP, "evidence", "m1", "mlx2", "dryrun")
        paths = [os.path.join(d, "8bit-judgement.standin.txt"), os.path.join(d, "4bit-judgement.standin.txt")]
        for p in paths:
            self.assertIn("weights_digest none\n", get(p))
        self.assertEqual(g.main(["pr_mlx2", "verdict"] + paths), 2)

    def test_the_standin_writes_the_computed_digest(self):
        src = get(os.path.join(HERE, "reference.py"))
        self.assertNotIn('"weights_digest none"', src)
        self.assertEqual(src.count('"weights_digest " + digest,'), 1)
        self.assertEqual(src.count("digest = load_weights_digest().weights_digest(ckpt)"), 1)


class RunnerFiles(unittest.TestCase):
    def test_the_runners_files_are_what_the_judge_reads(self):
        g = load(JUDGE, "pr_mlx2")
        vocab = 97
        r = cargo(["build", "--offline", "-q", "-p", CRATE, "--example", "constructed_run"], HERE)
        self.assertEqual(r.returncode, 0, r.stderr)
        target = os.environ.get("CARGO_TARGET_DIR", os.path.join(HERE, "target"))
        exe = os.path.join(target, "debug", "examples", "constructed_run")
        with tempfile.TemporaryDirectory() as root:
            cases = os.path.join(root, "cases.txt")
            cases_file(g, cases)
            for setting in ("gather-sdpa", "paged-decode"):
                run = os.path.join(root, setting)
                os.makedirs(run)
                r = subprocess.run([exe, cases, run, "8bit", setting, str(vocab)], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)
                ours = g.read_ours(run, "8bit", g.sha256_file(cases), vocab)
                self.assertEqual(ours["head"]["setting"], setting)
                for name in g.CASES:
                    x = g.load_rows("%s/8bit-%s.OURS.f32" % (run, name), vocab)
                    for row in range(g.FED):
                        self.assertEqual(g.our_token(x[row], row, ours["fed"][name]), ours["fed"][name][row])
                for name in g.JOINT:
                    j = "%s/8bit-%s.JOINT.f32" % (run, name)
                    self.assertEqual(g.sha256_file(j), ours["joint"][name])
                    self.assertEqual(ours["joint"][name], ours["sha"][name])
                # A second run into the same directory is refused, and leaves the first.
                before = get("%s/8bit-ours.txt" % run)
                r = subprocess.run([exe, cases, run, "8bit", setting, str(vocab)], capture_output=True, text=True)
                self.assertEqual(r.returncode, 2)
                self.assertEqual(get("%s/8bit-ours.txt" % run), before)
            # PR-MLX-3, from its committed case file, as its own judge reads a run.
            g3 = load(JUDGE_3, "pr_mlx3_judge")
            run = os.path.join(root, "mlx3")
            os.makedirs(run)
            r = subprocess.run([exe, CASES_3, run, "8bit", "gather-sdpa", str(vocab)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            ours = g3.read_ours(run, "8bit", g3.CASES_SHA256, vocab)
            self.assertEqual(tuple(ours["fed"]), g3.CASES)
            for name in g3.CASES:
                x = g.load_rows("%s/8bit-%s.OURS.f32" % (run, name), vocab)
                for row in range(g.FED):
                    self.assertEqual(g.our_token(x[row], row, ours["fed"][name]), ours["fed"][name][row])
            for name in g3.JOINT:
                self.assertEqual(ours["joint"][name], ours["sha"][name])
            with self.assertRaises(g3.Refused):
                g3.read_ours(os.path.join(root, "gather-sdpa"), "8bit", g.sha256_file(cases), vocab)


# Planted faults: (file under files/ or the stand-in digest, text, replacement). Each must make
# a test fail. Rust faults are caught by `cargo test` of files/ or by the judge cross-check above.
STRAY_ARM = """            (_, Some((name, _))) => {
                return Err(format!(
                    "case file: case {name} holds a line it should not ({line:?})"
                ))
            }
            // The header lines (the source digests) are the judge's to check.
            (_, None) => {}
"""
RUST_FAULTS = [
    ("decode is not free-running: the case's last id is fed again", "src/lib.rs",
     "        next = vec![token];\n    }\n    Ok((rows, fed))", "        next = vec![*case.ids.last().unwrap()];\n    }\n    Ok((rows, fed))"),
    ("joint run: the second sequence is fed its whole case again at every step", "src/lib.rs",
     "            next[i] = vec![token];", "            if i == 0 {\n                next[i] = vec![token];\n            }"),
    ("joint run of any pair, in any order", "src/lib.rs", "    if names != JOINT {", "    if false {"),
    ("header: commit written before setting", "src/lib.rs",
     '        let _ = writeln!(t, "setting {}", head.setting);\n        let _ = writeln!(t, "commit {}", head.commit);',
     '        let _ = writeln!(t, "commit {}", head.commit);\n        let _ = writeln!(t, "setting {}", head.setting);'),
    ("the setting line names one read whatever ran", "src/lib.rs",
     '        let _ = writeln!(t, "setting {}", head.setting);', '        let _ = writeln!(t, "setting gather-sdpa");'),
    ("32 rows per case, not 33", "src/lib.rs", "pub const ROWS: usize = FED + 1;", "pub const ROWS: usize = FED;"),
    ("logits written big-endian", "src/lib.rs", "rows.iter().flat_map(|v| v.to_le_bytes()).collect()",
     "rows.iter().flat_map(|v| v.to_be_bytes()).collect()"),
    ("the writer takes fed ids that are not their row's maximum", "src/lib.rs",
     '            check_row(row, t, self.vocab, &format!("case={name}, row={j}"))?;', "            let _ = (row, t);"),
    ("the case reader skips a stray line inside a case (as mlx2.rs did before review part 6)",
     "src/lib.rs", STRAY_ARM, "            _ => {}\n"),
    ("joint lines before the cases are complete", "src/lib.rs",
     "        if self.partial || self.cases.len() != self.criterion.cases.len() {", "        if self.partial {"),
    ("a run of PR-MLX-3 is filed under PR-MLX-2's name", "src/lib.rs",
     'writeln!(t, "{} ours", head.criterion.name);', 'writeln!(t, "PR-MLX-2 ours");'),
    ("a run may stop after the nine", "src/lib.rs",
     "        let want = self.criterion.cases.len();", "        let want = CASES.len();"),
]
PY_FAULTS = [
    ("the digest omits the scheme's 0x00", 'h.update(SCHEME + b"\\x00")', "h.update(SCHEME)"),
    ("tensors hashed in file order", "    tensors.sort(key=lambda t: t[0])\n", ""),
    ("a name in two files is hashed twice", "        if a[0] == b[0]:", "        if False:"),
    ("the data length is left out", "        h.update(_u64(nbytes))\n", ""),
]


class PlantedFaults(unittest.TestCase):
    def test_every_planted_fault_in_the_runner_files_is_caught(self):
        missed = []
        with tempfile.TemporaryDirectory() as root:
            crate = os.path.join(root, "files")
            # Fresh mtimes and a target dir of its own: cargo must not take a build of the
            # tree's files (or of an earlier fault) for this copy's.
            shutil.copytree(FILES, crate, ignore=shutil.ignore_patterns("target"), copy_function=shutil.copy)
            target = os.path.join(root, "target")
            with open(os.path.join(crate, "Cargo.toml"), "a") as f:
                f.write("\n[workspace]\n")
            clean = cargo(["test", "--offline", "-q"], crate, target)
            self.assertEqual(clean.returncode, 0, clean.stdout + clean.stderr)
            for what, rel, old, new in RUST_FAULTS:
                path = os.path.join(crate, rel)
                src = get(path)
                self.assertEqual(src.count(old), 1, "fault site not unique: " + what)
                with open(path, "w") as f:
                    f.write(src.replace(old, new))
                r = cargo(["test", "--offline", "--no-fail-fast"], crate, target)
                with open(path, "w") as f:
                    f.write(src)
                caught = [l.split()[1] for l in (r.stdout + r.stderr).splitlines()
                          if l.startswith("---- ") and l.endswith(" stdout ----")]
                if r.returncode != 0 and not caught:
                    missed.append(what + " (it broke the build, which is not a test catching it)")
                if r.returncode == 0:
                    missed.append(what)
                print("fault: %s -> caught by %s" % (what, ", ".join(caught) or "the build"))
        self.assertEqual(missed, [])

    def test_every_planted_fault_in_the_standin_digest_is_caught(self):
        src = get(DIGEST)
        missed = []
        for what, old, new in PY_FAULTS:
            self.assertEqual(src.count(old), 1, "fault site not unique: " + what)
            got = digest_scenarios(load(DIGEST, "weights_digest_fault", src.replace(old, new)))
            wrong = sorted(k for k, v in DIGEST_EXPECTED.items() if got[k] != v)
            if not wrong:
                missed.append(what)
            print("fault: %s -> caught by digest scenarios %s" % (what, wrong))
        self.assertEqual(missed, [])


if __name__ == "__main__":
    unittest.main()
