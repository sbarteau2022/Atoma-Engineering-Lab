"""Tests of scripts/verify/pr_mlx2.py: each gate of PR-MLX-2 failing alone on constructed
logits, each refusal, and planted faults in the judge's own source.

Provenance: written for this repository. Run: python3 -B -m unittest scripts/verify/test_pr_mlx2.py
The logits here are constructed test inputs for the judge. They are not model output and no
figure from this file is a result.
"""
import hashlib
import importlib.util
import os
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(HERE, "pr_mlx2.py")
V = 8000
LABEL = "8bit"


def load(text=None):
    spec = importlib.util.spec_from_file_location("pr_mlx2_under_test", SOURCE)
    mod = importlib.util.module_from_spec(spec)
    if text is None:
        spec.loader.exec_module(mod)
    else:
        exec(compile(text, SOURCE, "exec"), mod.__dict__)
    return mod


def put(path, data):
    with open(path, "wb" if isinstance(data, bytes) else "w") as f:
        f.write(data)


def get(path, mode="r"):
    with open(path, mode) as f:
        return f.read()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def rank_values(tie):
    """R32's logits by rank. The 10th and 11th largest sit closer than the margin, so the
    10th is not required in the top ten. `tie` puts the two largest closer than the margin."""
    v = np.empty(V, dtype=np.float64)
    v[:12] = 20.0 - 0.5 * np.arange(12)
    v[10] = v[9] - 0.02
    v[12:] = -5.0 - 0.001 * np.arange(12, V)
    if tie:
        v[1] = v[0] - 0.02
    return v


def ids_of(case_index, row):
    """rank -> id, a different rotation per position."""
    return (np.arange(V) + 37 * case_index + 11 * row + 5) % V


class Data:
    """Reference rows, the two half-precision arms and ours for all nine cases."""

    def __init__(self, g, tie_rows=()):
        self.g = g
        sign = np.where(np.arange(V) % 2 == 0, 1.0, -1.0)
        self.r, self.s, self.o, self.x, self.ids = {}, {}, {}, {}, {}
        for ci, name in enumerate(g.CASES):
            r = np.empty((g.ROWS, V), dtype=np.float32)
            ids = []
            for row in range(g.ROWS):
                by_id = ids_of(ci, row)
                ids.append(by_id)
                r[row, by_id] = rank_values(row % 3 != 0 if tie_rows == "most" else (ci, row) in tie_rows)
            self.ids[name] = ids
            self.r[name] = r
            self.s[name] = (r.astype(np.float64) + 0.01 * sign).astype(np.float32)
            for row in range(g.ROWS):
                # The largest half-precision error of the top 64 sits at rank 30, so d is 0.02.
                t = int(ids[row][30])
                self.s[name][row, t] = np.float32(float(r[row, t]) + 0.02)
            self.o[name] = (r.astype(np.float64) - 0.004 * sign).astype(np.float32)
            self.x[name] = (r.astype(np.float64) - 0.012 * sign).astype(np.float32)
        self.b = None
        self.joint = None

    def id_at(self, name, row, rank):
        return int(self.ids[name][row][rank])


def write_all(g, d, root, edit_reference=None, fed_override=None, cases_text=None):
    os.makedirs(os.path.join(root, "ref"))
    os.makedirs(os.path.join(root, "a"))
    os.makedirs(os.path.join(root, "b"))
    cases_path = os.path.join(root, "cases.txt")
    lines = ["PR-MLX-2 cases", "source_reference_sha256 " + "0" * 64, "source_ids_sha256 " + g.IDS_SHA256]
    for name in g.CASES:
        n = g.NEW[name][1] - g.NEW[name][0] if name in g.NEW else 3
        lines += ["case " + name, "ids %d %s" % (n, " ".join(["1"] * n)), "end"]
    put(cases_path, cases_text if cases_text is not None else "\n".join(lines) + "\n")
    cases_sha = g.sha256_file(cases_path)

    fed = {}
    for name in g.CASES:
        fed[name] = [g.lowest_argmax(d.x[name][row]) for row in range(g.FED)]
    if fed_override:
        for (name, row), t in fed_override.items():
            fed[name][row] = t

    def ours(directory, rows_of, joint_of):
        text = [
            "PR-MLX-2 ours", "checkpoint_label " + LABEL, "weights_digest " + "ab" * 32,
            "setting gather-sdpa", "commit " + "cd" * 32, "cases_sha256 " + cases_sha, "vocab %d" % V,
        ]
        for name in g.CASES:
            raw = rows_of[name].astype("<f4").tobytes()
            put(os.path.join(directory, "%s-%s.OURS.f32" % (LABEL, name)), raw)
            text += ["case " + name, "fed32 " + " ".join(map(str, fed[name])), "OURS_sha256 " + sha(raw), "end"]
        for name in g.JOINT:
            raw = joint_of[name].astype("<f4").tobytes()
            put(os.path.join(directory, "%s-%s.JOINT.f32" % (LABEL, name)), raw)
            text.append("joint %s JOINT_sha256 %s" % (name, sha(raw)))
        path = os.path.join(directory, "%s-ours.txt" % LABEL)
        put(path, "\n".join(text) + "\n")
        return path

    joint = d.joint if d.joint is not None else d.x
    a_path = ours(os.path.join(root, "a"), d.x, joint)
    ours(os.path.join(root, "b"), d.b if d.b is not None else d.x, joint)

    # The reference side, by the same calls reference.py mlx2 makes.
    head = [
        "PR-MLX-2 reference", "checkpoint_label " + LABEL, "cases_sha256 " + cases_sha,
        "ours_sha256 " + g.sha256_file(a_path), "vocab %d" % V,
    ]
    body = []
    for name in g.CASES:
        raw = d.r[name].astype("<f4").tobytes()
        put(os.path.join(root, "ref", "%s-%s.R32.f32" % (LABEL, name)), raw)
        body += ["case " + name, "fed32 " + " ".join(map(str, fed[name])), "R32_sha256 " + sha(raw)]
        for row in range(g.ROWS):
            q = g.ref_position(d.r[name][row], d.s[name][row], d.o[name][row])
            arms = []
            for arm, rows in (("S", d.s[name]), ("O", d.o[name])):
                token = g.lowest_argmax(rows[row])
                arms.append((arm, token, g.gates_position(rows[row], d.r[name][row], q, token)))
            body.append(g.format_ref_pos(row, q, arms))
        body.append("end")
    ref_txt = os.path.join(root, "ref", "%s-reference2.txt" % LABEL)
    text = "\n".join(head + body) + "\n"
    if edit_reference:
        text = edit_reference(text)
    put(ref_txt, text)
    return cases_path, ref_txt


def run(g, d, after=None, **kw):
    """(exit status, failing gates, server width) of one judgement."""
    with tempfile.TemporaryDirectory() as root:
        cases_path, ref_txt = write_all(g, d, root, **kw)
        if after:
            after(root)
        report = os.path.join(root, "report.txt")
        code = g.main([
            "pr_mlx2", "judge", cases_path, ref_txt, os.path.join(root, "ref"),
            os.path.join(root, "a"), os.path.join(root, "b"), LABEL, report,
        ])
        if code == 2:
            return (2, (), "")
        lines = get(report).splitlines()
        failing = tuple(l.split(":")[0] for l in lines if l.startswith("gate") and ": FAIL" in l)
        width = [l for l in lines if l.startswith("server_width")][0]
        return (code, failing, width)


def scenarios(g):
    """Every case of interest, each changing one thing against a passing base."""
    out = {}
    base = Data(g)
    out["base"] = run(g, base)

    d = Data(g)
    row = d.x["p1-256"][4]
    far = np.array([d.id_at("p1-256", 4, k) for k in range(g.TOP, V)])
    sign = np.where(far % 2 == 0, 1.0, -1.0)
    row[far] = (d.r["p1-256"][4][far].astype(np.float64) - 0.032 * sign).astype(np.float32)
    out["mean error alone"] = run(g, d)

    d = Data(g)
    t = d.id_at("one", 7, 40)
    d.x["one"][7][t] = np.float32(float(d.r["one"][7][t]) + 0.06)
    out["error in the top 64 alone"] = run(g, d)

    d = Data(g)
    t = d.id_at("p1-64", 20, 40)
    d.x["p1-64"][20][t] = np.float32(float(d.r["p1-64"][20][t]) + 0.03)
    out["error in the top 64 inside the bound"] = run(g, d)

    d = Data(g)
    d.x["new-b"][32][d.id_at("new-b", 32, 100)] = np.float32(25.0)
    out["token outside the top 64 alone"] = run(g, d)

    d = Data(g)
    d.x["chat-b04"][32][d.id_at("chat-b04", 32, 100)] = np.float32(19.7)
    d.x["chat-b04"][32][d.id_at("chat-b04", 32, 101)] = np.float32(19.8)
    out["top ten alone"] = run(g, d)

    d = Data(g)
    d.b = {k: v.copy() for k, v in d.x.items()}
    last = d.b["new-c"][32]
    last[d.id_at("new-c", 32, 5000)] = np.nextafter(last[d.id_at("new-c", 32, 5000)], np.float32(0))
    out["second run differs in one bit"] = run(g, d)

    out["most positions near ties"] = run(g, Data(g, tie_rows="most"))

    d = Data(g, tie_rows={(2, 6)})
    first, second = d.id_at("p1-64", 6, 0), d.id_at("p1-64", 6, 1)
    d.x["p1-64"][6][first] = d.r["p1-64"][6][first] - np.float32(0.015)
    d.x["p1-64"][6][second] = d.r["p1-64"][6][second] + np.float32(0.015)
    out["near tie, ours takes the other candidate"] = run(g, d)

    d = Data(g)
    d.joint = {k: v.copy() for k, v in d.x.items()}
    d.joint["chat-b02"][3][0] += np.float32(1.0)
    out["joint differs from solo"] = run(g, d)

    d = Data(g)
    out["refused: fed id is not the row's largest"] = run(
        g, d, fed_override={("p1-1024", 9): d.id_at("p1-1024", 9, 1)}
    )

    def corrupt_r32(root):
        p = os.path.join(root, "ref", "%s-one.R32.f32" % LABEL)
        raw = bytearray(get(p, "rb"))
        raw[100] ^= 1
        put(p, bytes(raw))

    out["refused: float32 logits changed after the reference"] = run(g, Data(g), after=corrupt_r32)
    out["refused: reference text edited"] = run(
        g, Data(g), edit_reference=lambda t: t.replace("decided yes", "decided no", 1)
    )

    def other_cases(root):
        p = os.path.join(root, "a", "%s-ours.txt" % LABEL)
        put(p, get(p).replace("cases_sha256 ", "cases_sha256 f", 1))

    out["refused: ours ran another case file"] = run(g, Data(g), after=other_cases)

    def rerun_after_reference(root):
        for side in ("a", "b"):
            p = os.path.join(root, side, "%s-ours.txt" % LABEL)
            put(p, get(p).replace("setting gather-sdpa", "setting paged-decode", 1))

    out["refused: ours is not the run the reference saw"] = run(g, Data(g), after=rerun_after_reference)

    d = Data(g)
    d.x["new-a"][32][17] = np.float32("nan")
    out["refused: a logit of ours is not finite"] = run(g, d)
    return out


W2 = "server_width 2 or more"
EXPECTED = {
    "base": (0, (), W2),
    "mean error alone": (1, ("gate 1 mean error",), W2),
    "error in the top 64 alone": (1, ("gate 2 error where it matters",), W2),
    "error in the top 64 inside the bound": (0, (), W2),
    "token outside the top 64 alone": (1, ("gate 3 the token",), W2),
    "top ten alone": (1, ("gate 4 the top ten",), W2),
    "second run differs in one bit": (1, ("gate 5 same twice",), W2),
    "most positions near ties": (1, ("gate 6 not empty",), W2),
    "near tie, ours takes the other candidate": (0, (), W2),
    "joint differs from solo": (0, (), "server_width 1"),
    "refused: fed id is not the row's largest": (2, (), ""),
    "refused: float32 logits changed after the reference": (2, (), ""),
    "refused: reference text edited": (2, (), ""),
    "refused: ours ran another case file": (2, (), ""),
    "refused: ours is not the run the reference saw": (2, (), ""),
    "refused: a logit of ours is not finite": (2, (), ""),
}

# (what the fault is, text in the source, text that replaces it)
FAULTS = [
    ("gate 1 bound doubled", 'g1 = mean <= 2.0 * q["e_mean"]', 'g1 = mean <= 4.0 * q["e_mean"]'),
    ("gate 2 bound widened", 'g2 = worst <= 2.0 * q["d"]', 'g2 = worst <= 8.0 * q["d"]'),
    ("margin halved", "out = decide(r, 4.0 * d, top)", "out = decide(r, 2.0 * d, top)"),
    ("every position decided", "decided = gap > m", "decided = gap >= 0.0"),
    ("gate 3 always holds", 'g3 = token in q["candidates"]', "g3 = True"),
    ("top ten is top eleven", "x64 > x64[i])) < 10", "x64 > x64[i])) < 11"),
    ("gate 6 always holds", "g6 = 2 * decided >= total", "g6 = True"),
    ("second run's logits not compared", 'and a["sha"][n] == b["sha"][n]', ""),
    ("e_mean takes the smaller arm", "e_mean = max(mean_abs(s, r), mean_abs(o, r))",
     "e_mean = min(mean_abs(s, r), mean_abs(o, r))"),
    ("d takes the smaller arm", "    d = max(\n", "    d = min(\n"),
    ("only eight ids checked", "head = ordered[:top]\n    e_mean", "head = ordered[:8]\n    e_mean"),
    ("judge checks only eight ids", '"head": [int(i) for i in ordered[:top]]',
     '"head": [int(i) for i in ordered[:8]]'),
    ("greedy check removed", "if not float(x[t]) == float(np.max(x)):", "if False:"),
    ("near tie has one candidate", "if r64[first] - r64[int(i)] <= m]", "if r64[first] - r64[int(i)] <= 0.0]"),
    ("joint always equal", 'if a["joint"][name] != a["sha"][name]:', "if False:"),
    ("the tenth is always required", "if r64[int(i)] - eleventh > m]", "if r64[int(i)] - eleventh > -1.0]"),
    ("float32 file not checked", 'if sha256_file(r_path) != rcases[name]["R32_sha256"]:', "if False:"),
    ("non-finite logits accepted", "if not np.isfinite(x).all():", "if False:"),
    ("reference not bound to run A", 'if rhead.get("ours_sha256") != sha256_file(a["path"]):', "if False:"),
    ("reference text not checked against its logits", "if q[key] != again[key]:", "if False:"),
]


class Judge(unittest.TestCase):
    def test_each_gate_and_each_refusal_alone(self):
        got = scenarios(load())
        for name, want in EXPECTED.items():
            self.assertEqual(got[name], want, name)
        self.assertEqual(set(got), set(EXPECTED))

    def test_every_planted_fault_changes_an_outcome(self):
        source = get(SOURCE)
        missed = []
        for what, old, new in FAULTS:
            self.assertEqual(source.count(old), 1, "fault site not unique: " + what)
            if scenarios(load(source.replace(old, new))) == EXPECTED:
                missed.append(what)
        self.assertEqual(missed, [])

    def test_the_case_file_is_refused_when_not_cut_from_the_named_ids(self):
        g = load()
        with tempfile.TemporaryDirectory() as root:
            ids = os.path.join(root, "ids.u32")
            np.arange(40000, dtype="<u4").tofile(ids)
            ref = os.path.join(root, "reference.txt")
            put(ref, "case one\nids 1 5\n")
            self.assertEqual(g.main(["pr_mlx2", "cases", ref, ids, os.path.join(root, "c.txt")]), 2)

    def test_a_verdict_needs_both_checkpoints_of_one_run(self):
        g = load()
        with tempfile.TemporaryDirectory() as root:
            def report(label, result, commit="cd"):
                p = os.path.join(root, "%s-%s.txt" % (label, commit))
                put(p, 
                    "PR-MLX-2 judgement\ncheckpoint_label %s\nsetting gather-sdpa\ncommit %s\n"
                    "cases_sha256 aa\ncheckpoint_result %s\n" % (label, commit, result)
                )
                return p
            both = [report("8bit", "PASS"), report("4bit", "PASS")]
            self.assertEqual(g.main(["pr_mlx2", "verdict"] + both), 0)
            self.assertEqual(g.main(["pr_mlx2", "verdict", both[0], report("4bit", "FAIL", "ce")]), 2)
            self.assertEqual(g.main(["pr_mlx2", "verdict", both[0]]), 2)
            fail = report("4bit", "FAIL")
            self.assertEqual(g.main(["pr_mlx2", "verdict", both[0], fail]), 1)


if __name__ == "__main__":
    unittest.main()
