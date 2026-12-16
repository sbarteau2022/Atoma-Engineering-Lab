"""Tests of scripts/verify/pr_mlx3_judge.py: each gate of PR-MLX-3 failing alone in one part, each refusal,
and planted faults in the judge, each caught by the scenario named beside it.

Provenance: written for this repository, 2026-12-16. The logits are constructed inputs for the judge. They are
not model output and no figure from this file is a result.
Run: python3 -B -m unittest scripts/verify/test_pr_mlx3_judge.py
"""
import contextlib
import hashlib
import importlib.util
import io
import os
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.join(HERE, "..", "..")
SOURCE = os.path.join(HERE, "pr_mlx3_judge.py")
CASES_FILE = os.path.join(TOP, "evidence", "m1", "mlx3", "cases-mlx3.txt")
V = 1000
LABEL = "8bit"
SIGN = np.where(np.arange(V) % 2 == 0, 1.0, -1.0)


def load(text=None):
    spec = importlib.util.spec_from_file_location("pr_mlx3_judge_under_test", SOURCE)
    mod = importlib.util.module_from_spec(spec)
    if text is None:
        spec.loader.exec_module(mod)
    else:
        exec(compile(text, SOURCE, "exec"), mod.__dict__)
    return mod


def get(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def put(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


class Data:
    """The references and ours for the thirteen cases. At every position d is 0.5 (one id of the 64), so the
    margin is 2; gate 1a's bound is about 0.1; ours is 0.012 off with no offset."""

    def __init__(self, g, ties=0):
        """`ties`: how many of the held-out positions hold their two largest closer than the margin."""
        self.g = g
        rank = np.empty(V)
        rank[0] = 30.0
        rank[1:12] = 20.0 - 0.5 * np.arange(1, 12)
        rank[12:] = 14.4 - 0.0001 * np.arange(12, V)
        tied = rank.copy()
        tied[1] = tied[0] - 0.02
        self.r, self.s, self.o, self.x = {}, {}, {}, {}
        seen = 0
        for ci, name in enumerate(g.CASES):
            r = np.empty((g.ROWS, V))
            for row in range(g.ROWS):
                tie = name.startswith("held") and seen < ties
                seen += tie
                r[row, self.ids(ci, row)] = tied if tie else rank
            self.r[name] = r
            self.s[name] = r + 0.05 * SIGN
            self.o[name] = r - 0.02 * SIGN
            for row in range(g.ROWS):
                t = self.ids(ci, row)[30]
                self.s[name][row, t] = r[row, t] + 0.5
            self.x[name] = r - 0.012 * SIGN
        self.b = self.joint = self.joint_b = None

    @staticmethod
    def ids(ci, row):
        return (np.arange(V) + 37 * ci + 11 * row + 5) % V

    def at(self, name, row, rank):
        """The id R32 holds at this rank."""
        return int(self.ids(self.g.CASES.index(name), row)[rank])


def raw(rows):
    return rows.astype("<f4").tobytes()


def write_all(g, d, root, edit_reference):
    """A run and its reference as the runner and reference.py write them. Returns the judge's arguments."""
    for sub in ("ref", "a", "b"):
        os.makedirs(os.path.join(root, sub))
    fed = {n: [g.g2.lowest_argmax(np.float32(d.x[n][row])) for row in range(g.FED)] for n in g.CASES}

    def save(sub, name, kind, rows):
        data = raw(rows)
        with open(os.path.join(root, sub, "%s-%s.%s.f32" % (LABEL, name, kind)), "wb") as f:
            f.write(data)
        return hashlib.sha256(data).hexdigest()

    def ours(sub, rows, joint):
        text = ["PR-MLX-3 ours", "checkpoint_label " + LABEL, "weights_digest " + g.g2.WEIGHTS_DIGEST[LABEL],
                "setting gather-sdpa", "commit " + "cd" * 20, "cases_sha256 " + g.CASES_SHA256, "vocab %d" % V]
        for n in g.CASES:
            text += ["case " + n, "fed32 " + " ".join(map(str, fed[n])), "OURS_sha256 " + save(sub, n, "OURS", rows[n]), "end"]
        text += ["joint %s JOINT_sha256 %s" % (n, save(sub, n, "JOINT", joint[n])) for n in g.JOINT]
        put(os.path.join(root, sub, LABEL + "-ours.txt"), "\n".join(text) + "\n")

    ours("a", d.x, d.joint or d.x)
    ours("b", d.b or d.x, d.joint_b or d.b or d.x)
    b_max, _ = g.bounds_1b(LABEL)
    text = ["PR-MLX-3 reference", "checkpoint_label " + LABEL, "cases_sha256 " + g.CASES_SHA256,
            "ours_sha256 " + g.g2.sha256_file(os.path.join(root, "a", LABEL + "-ours.txt")),
            "vocab %d" % V, "R32_output_dtype mlx.core.float32"]
    for n in g.CASES:
        text += ["case " + n, "fed32 " + " ".join(map(str, fed[n]))]
        text += ["%s_sha256 %s" % (k, save("ref", n, k, rows[n])) for k, rows in (("R32", d.r), ("S", d.s), ("O", d.o))]
        r, s, o = (np.float32(rows[n]) for rows in (d.r, d.s, d.o))
        text += [g.reference_pos(row, r[row], s[row], o[row], b_max)[1] for row in range(g.ROWS)] + ["end"]
    ref = os.path.join(root, "ref", LABEL + "-reference3.txt")
    put(ref, edit_reference("\n".join(text) + "\n"))
    return [ref, os.path.join(root, "ref"), os.path.join(root, "a"), os.path.join(root, "b"), LABEL,
            os.path.join(root, "report.txt")]


def run(g, d, after=lambda root: None, edit_reference=lambda t: t, cases=CASES_FILE):
    """(exit status, failing gates or the refusal, server width)."""
    with tempfile.TemporaryDirectory() as root:
        args = write_all(g, d, root, edit_reference)
        after(root)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = g.main(["judge", "judge", cases] + args)
        if code == 2:
            return 2, err.getvalue().partition("refused: ")[2].strip()
        lines = get(args[-1]).splitlines()
        failing = tuple(l[5:].split(":")[0] for l in lines if l.startswith("gate") and ": FAIL" in l)
        return code, failing, [l for l in lines if l.startswith("server_width")][0][13:]


def edit_file(rel, old, new):
    def after(root):
        path = os.path.join(root, rel)
        text = get(path)
        assert old in text
        put(path, text.replace(old, new, 1))
    return after


def flip(rel):
    def after(root):
        path = os.path.join(root, rel)
        with open(path, "r+b") as f:
            f.seek(100)
            byte = f.read(1)[0]
            f.seek(100)
            f.write(bytes([byte ^ 1]))
    return after


SCENARIOS = {}


def scenario(*want):
    def keep(f):
        SCENARIOS[f.__name__] = (f, want)
        return f
    return keep


W2 = "2 or more"


@scenario(0, (), W2)
def base(g):
    return run(g, Data(g))


@scenario(0, (), W2)
def a_constant_under_b_max(g):
    # 0.40 is over the 4-bit B_max and under the 8-bit one, and four times gate 1a's bound.
    d = Data(g)
    d.x["new-a"][16] += 0.40
    return run(g, d)


@scenario(1, ("1b offset at every position, old",), W2)
def a_constant_over_b_max(g):
    d = Data(g)
    d.x["new-a"][16] -= 0.45
    return run(g, d)


@scenario(1, ("1b offset on average, held-out",), W2)
def offsets_on_the_held_out_prompts(g):
    # 0.04 of either sign: the mean of the sizes is over B_avg, the mean over both parts and the signed mean are not.
    d = Data(g)
    for name in g.g3.HELD:
        d.x[name][::2] += 0.04
        d.x[name][1::2] -= 0.04
    return run(g, d)


@scenario(1, ("1a shape error, old",), W2)
def shape_error_at_one_old_position(g):
    d = Data(g)
    far = [d.at("p1-256", 4, k) for k in range(64, V)]
    d.x["p1-256"][4, far] = d.r["p1-256"][4, far] - 0.12 * SIGN[far]
    return run(g, d)


@scenario(1, ("1a shape error, held-out",), W2)
def shape_error_at_one_held_out_position(g):
    d = Data(g)
    far = [d.at("held-d", 32, k) for k in range(64, V)]
    d.x["held-d"][32, far] = d.r["held-d"][32, far] - 0.12 * SIGN[far]
    return run(g, d)


@scenario(1, ("2 error where it matters, held-out",), W2)
def error_in_the_top_64(g):
    d = Data(g)
    d.x["held-a"][7, d.at("held-a", 7, 40)] += 1.2
    return run(g, d)


@scenario(1, ("3 the token, old",), W2)
def another_token(g):
    d = Data(g)
    d.x["new-b"][32, d.at("new-b", 32, 100)] = 31.0
    return run(g, d)


@scenario(1, ("4 the top ten, held-out",), W2)
def top_ten(g):
    d = Data(g)
    for k in range(100, 106):
        d.x["held-b"][32, d.at("held-b", 32, k)] = 18.0
    return run(g, d)


@scenario(1, ("5 same twice, held-out",), W2)
def second_run_differs_in_one_bit(g):
    d = Data(g)
    d.b = {k: np.float32(v) for k, v in d.x.items()}
    d.b["held-c"][32, 5] = np.nextafter(d.b["held-c"][32, 5], np.float32(0))
    return run(g, d)


@scenario(0, (), W2)
def half_of_the_held_out_decided(g):
    return run(g, Data(g, ties=66))


@scenario(1, ("6 not empty, held-out",), W2)
def one_under_half_of_the_held_out_decided(g):
    return run(g, Data(g, ties=67))


@scenario(0, (), "1")
def joint_of_run_b_differs_from_solo(g):
    d = Data(g)
    d.joint_b = {k: v.copy() for k, v in d.x.items()}
    d.joint_b["chat-b02"][3, 0] += 1.0
    return run(g, d)


@scenario(2, "is not the committed case file")
def other_case_file(g):
    return run(g, Data(g), cases=os.path.join(TOP, "sandbox", "mlx-executor", "parity", "cases-mlx2.txt"))


@scenario(2, "the reference text is not what its logits give")
def reference_text_edited(g):
    return run(g, Data(g), edit_reference=lambda t: t.replace("decided yes", "decided no", 1))


@scenario(2, "states another R32_output_dtype")
def reference_in_half_precision(g):
    return run(g, Data(g), edit_reference=lambda t: t.replace("mlx.core.float32", "mlx.core.bfloat16"))


@scenario(2, "the O logits are not the ones the reference recorded")
def reference_logits_changed(g):
    return run(g, Data(g), after=flip("ref/8bit-held-a.O.f32"))


@scenario(2, "was not computed on the ids of run A")
def ours_rewritten_after_the_reference(g):
    def both(root):
        for side in "ab":
            edit_file(side + "/8bit-ours.txt", "setting gather-sdpa", "setting paged-decode")(root)
    return run(g, Data(g), after=both)


@scenario(2, "runs A and B differ in commit")
def runs_of_two_commits(g):
    return run(g, Data(g), after=edit_file("b/8bit-ours.txt", "commit cd", "commit ce"))


@scenario(2, "the logits of held-d are not the ones the run recorded")
def ours_changed(g):
    return run(g, Data(g), after=flip("a/8bit-held-d.OURS.f32"))


@scenario(2, "the joint logits of p1-64 are not the ones the run recorded")
def joint_changed(g):
    return run(g, Data(g), after=flip("b/8bit-p1-64.JOINT.f32"))


@scenario(2, "a logit is not finite")
def ours_not_finite(g):
    d = Data(g)
    d.x["held-c"][32, d.at("held-c", 32, 500)] = -np.inf
    return run(g, d)


@scenario(2, "does not attain its row's maximum")
def ours_not_greedy(g):
    d = Data(g)
    t, other = (d.at("one", 9, k) for k in (0, 1))

    def after(root):
        for side in "ab":
            path = os.path.join(root, side, "8bit-ours.txt")
            head, sep, rest = get(path).partition("case one\nfed32 ")
            ids, tail = rest.split("\n", 1)
            ids = ids.split()
            assert ids[9] == str(t)
            ids[9] = str(other)
            put(path, head + sep + " ".join(ids) + "\n" + tail)
        ref = os.path.join(root, "ref", "8bit-reference3.txt")
        text = get(ref).replace(" ".join(map(str, fed_of(g, d, "one"))), " ".join(ids))
        old = [l for l in text.splitlines() if l.startswith("ours_sha256 ")][0]
        put(ref, text.replace(old, "ours_sha256 " + g.g2.sha256_file(os.path.join(root, "a", "8bit-ours.txt"))))
    return run(g, d, after=after)


def fed_of(g, d, name):
    return [g.g2.lowest_argmax(np.float32(d.x[name][row])) for row in range(g.FED)]


def judgement(g, label, parts=("PASS", "PASS"), result="PASS", **other):
    f = {"checkpoint_label": label, "weights_digest": g.g2.WEIGHTS_DIGEST[label], "setting": "gather-sdpa",
         "commit": "cd", "judge_sha256": g.judge_sha256(), "cases_sha256": g.CASES_SHA256,
         "calibration_sha256": g.ROWS_SHA256, **other}
    lines = ["PR-MLX-3 judgement"] + ["%s %s" % kv for kv in f.items()]
    lines += ["part_result %s %s" % (p, v) for (p, _), v in zip(g.PARTS, parts)] + ["checkpoint_result " + result]
    return "\n".join(lines) + "\n"


def verdict(g, first, second):
    with tempfile.TemporaryDirectory() as root:
        paths = [os.path.join(root, n) for n in "12"]
        for p, text in zip(paths, (first, second)):
            put(p, text)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                return g.main(["judge", "verdict"] + paths)
            except Exception as e:  # a planted fault may make the verdict fall over; that is an outcome
                return "crashed: " + type(e).__name__


def verdicts(g):
    good = judgement(g, "4bit")
    return {
        "both pass": verdict(g, judgement(g, "8bit"), good),
        "one fails": verdict(g, judgement(g, "8bit", ("PASS", "FAIL"), "FAIL"), good),
        "a part fails under a passing result": verdict(g, judgement(g, "8bit", ("PASS", "FAIL")), good),
        "a part is missing": verdict(g, judgement(g, "8bit", ("PASS",)), good),
        "one checkpoint twice": verdict(g, good, good),
        "other weights": verdict(g, judgement(g, "8bit", weights_digest=g.g2.WEIGHTS_DIGEST["4bit"]), good),
        "another judge": verdict(g, judgement(g, "8bit", judge_sha256="00"), good),
        "another calibration": verdict(g, judgement(g, "8bit", calibration_sha256="00"), good),
        "two settings": verdict(g, judgement(g, "8bit", setting="paged-decode"), good),
    }


VERDICTS = {
    "both pass": 0, "one fails": 1, "a part fails under a passing result": 1, "a part is missing": 2,
    "one checkpoint twice": 2, "other weights": 2, "another judge": 2, "another calibration": 2, "two settings": 2,
}

# (the fault, text in the judge, its replacement, the scenario that must catch it)
FAULTS = [
    ("offset not removed", '"1a": shape <=', '"1a": g["mean"] <=', a_constant_under_b_max),
    ("B_max ignored", '"1b": abs(offset) <= b_max', '"1b": True', a_constant_over_b_max),
    ("only positive offsets bounded", '"1b": abs(offset) <= b_max', '"1b": offset <= b_max', a_constant_over_b_max),
    ("B_avg ignored", "average <= b_avg,", "True,", offsets_on_the_held_out_prompts),
    ("offsets of two signs cancel in the average", 'fsum(abs(g["offset"])', 'fsum((g["offset"])', offsets_on_the_held_out_prompts),
    ("bounds of the other checkpoint", 'if r["label"] == label]', 'if r["label"] == "4bit"]', a_constant_under_b_max),
    ("held-out part merged into the old part", "part_gates([p for n in names for p in read[n]]",
     "part_gates([p for n in CASES for p in read[n]]", offsets_on_the_held_out_prompts),
    ("held-out part not judged", "    for part, names in PARTS:\n", "    for part, names in PARTS[:1]:\n", shape_error_at_one_held_out_position),
    ("held-out part does not decide", "passed = passed and good", "passed = passed or good", shape_error_at_one_held_out_position),
    ("gate 6 counted over both parts together", "2 * decided >= n,",
     "2 * sum(d for ps in _all.values() for d, _ in ps) >= sum(map(len, _all.values())),", one_under_half_of_the_held_out_decided),
    ("gate 6 a position short", "2 * decided >= n,", "2 * (decided + 1) >= n,", one_under_half_of_the_held_out_decided),
    ("gate 6 wants more than half", "2 * decided >= n,", "2 * decided > n,", half_of_the_held_out_decided),
    ("one failing position does not fail the part", "failed[k] == 0", "failed[k] <= 1", shape_error_at_one_old_position),
    ("gate 1a bound doubled", 'shape <= q["shape_bound"]', 'shape <= 2 * q["shape_bound"]', shape_error_at_one_old_position),
    ("gate 2 always holds", '"2": g["g2"]', '"2": True', error_in_the_top_64),
    ("gate 3 always holds", '"3": g["g3"]', '"3": True', another_token),
    ("gate 4 always holds", '"4": g["g4"]', '"4": True', top_ten),
    ("run B's logits not compared", ' and a["sha"][n] == b["sha"][n]', "", second_run_differs_in_one_bit),
    ("gate 7 reads run A only", "for run in (a, b) for n in JOINT", "for run in (a,) for n in JOINT", joint_of_run_b_differs_from_solo),
    ("any case file", "if g2.sha256_file(path) != CASES_SHA256:", "if False:", other_case_file),
    ("reference text not checked", 'if "pos " + rcases[name]["pos"][row] != text:', "if False:", reference_text_edited),
    ("reference logits not checked", 'if g2.sha256_file(path) != rcases[name].get(kind + "_sha256"):', "if False:", reference_logits_changed),
    ("reference of another run", 'if rhead.get("ours_sha256") != g2.sha256_file(a["path"]):', "if False:", ours_rewritten_after_the_reference),
    ("runs of two commits", 'if a["head"][key] != b["head"][key]:', "if False:", runs_of_two_commits),
    ("ours not checked", '.OURS.f32" % (directory, label, name)) != sha[name]:', '.OURS.f32" % (directory, label, name)) == "":', ours_changed),
    ("joint not checked", '.JOINT.f32" % (directory, label, name)) != joint[name]:', '.JOINT.f32" % (directory, label, name)) == "":', joint_changed),
]
VERDICT_FAULTS = [
    ("part results not read", ' and set(f["parts"].values()) == {"PASS"}', ""),
    ("a missing part accepted", 'if set(parts) != {"part_result " + part for part, _ in PARTS}:', "if False:"),
    ("labels not bound to weights", '("weights_digest", g2.WEIGHTS_DIGEST[label]), ', ""),
    ("judges not compared", '("judge_sha256", judge_sha256()),', ""),
    ("two settings accepted", 'if len({(f["setting"], f["commit"]) for f in found.values()}) != 1:', "if False:"),
]


def outcome(g, f, want):
    """Whether the scenario comes out as expected, and what came out."""
    try:
        got = f(g)
    except Exception as e:  # a planted fault may make the judge fall over; that is an outcome
        return False, "%s: %s" % (type(e).__name__, e)
    return (got[0] == 2 and want[1] in got[1]) if want[0] == 2 else got == want, got


class Judge(unittest.TestCase):
    def test_each_gate_and_each_refusal_alone(self):
        g = load()
        for name, (f, want) in SCENARIOS.items():
            with self.subTest(name):
                ok, got = outcome(g, f, want)
                self.assertTrue(ok, "%s: expected %s, got %s" % (name, want, got))

    def test_every_planted_fault_is_caught(self):
        source = get(SOURCE)
        for what, old, new, f in FAULTS:
            with self.subTest(what):
                self.assertEqual(source.count(old), 1, "fault site not unique")
                text = source.replace(old, new)
                if "_all" in new:
                    text = text.replace("    read = {}\n", "    global _all\n    read = _all = {}\n")
                ok, got = outcome(load(text), f, SCENARIOS[f.__name__][1])
                self.assertFalse(ok, "not caught by %s" % f.__name__)
                self.assertIsInstance(got, tuple, "the fault broke the judge, which is not a test catching it: %s" % (got,))

    def test_the_verdict(self):
        self.assertEqual(verdicts(load()), VERDICTS)
        source = get(SOURCE)
        for what, old, new in VERDICT_FAULTS:
            with self.subTest(what):
                self.assertEqual(source.count(old), 1, "fault site not unique")
                self.assertNotEqual(verdicts(load(source.replace(old, new))), VERDICTS)

    def test_the_bounds_are_the_frozen_blocks(self):
        g = load()
        block = get(os.path.join(TOP, "ONE_MIND.md")).partition("PREREG:PR-MLX-3:BEGIN")[2].partition("PREREG:PR-MLX-3:END")[0]
        for label, name in (("8bit", "8-bit"), ("4bit", "4-bit")):
            self.assertIn("| %s | %.6f | %.6f |" % (name, *g.bounds_1b(label)), block)


if __name__ == "__main__":
    unittest.main()
