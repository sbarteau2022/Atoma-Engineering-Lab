"""Tests of scripts/verify/pr_mlx2.py: each gate of PR-MLX-2 failing alone on constructed
logits, each refusal, and planted faults in the judge's own source.

Provenance: written for this repository. Run: python3 -B -m unittest scripts/verify/test_pr_mlx2.py
The logits here are constructed test inputs for the judge. They are not model output and no
figure from this file is a result.
"""
import hashlib
import contextlib
import importlib.util
import io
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
        self.joint_b = None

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
    joint_b = d.joint_b if d.joint_b is not None else joint
    ours(os.path.join(root, "b"), d.b if d.b is not None else d.x, joint_b)

    # The reference side, by the same calls reference.py mlx2 makes.
    head = [
        "PR-MLX-2 reference", "checkpoint_label " + LABEL, "cases_sha256 " + cases_sha,
        "ours_sha256 " + g.sha256_file(a_path), "vocab %d" % V,
        "R32_output_dtype mlx.core.float32",
    ]
    body = []
    for name in g.CASES:
        raw = d.r[name].astype("<f4").tobytes()
        put(os.path.join(root, "ref", "%s-%s.R32.f32" % (LABEL, name)), raw)
        body += ["case " + name, "fed32 " + " ".join(map(str, fed[name])), "R32_sha256 " + sha(raw)]
        for arm, rows in (("S", d.s[name]), ("O", d.o[name])):
            raw = rows.astype("<f4").tobytes()
            put(os.path.join(root, "ref", "%s-%s.%s.f32" % (LABEL, name, arm)), raw)
            body.append("%s_sha256 %s" % (arm, sha(raw)))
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
    code, lines = judged(g, d, after, **kw)
    if code == 2:
        return (2, (), "")
    failing = tuple(l.split(":")[0] for l in lines if l.startswith("gate") and ": FAIL" in l)
    width = [l for l in lines if l.startswith("server_width")][0]
    return (code, failing, width)


def judged(g, d, after=None, **kw):
    """(exit status, the lines of the judgement) of one judgement."""
    with tempfile.TemporaryDirectory() as root:
        cases_path, ref_txt = write_all(g, d, root, **kw)
        if after:
            after(root)
        report = os.path.join(root, "report.txt")
        code = g.main([
            "pr_mlx2", "judge", cases_path, ref_txt, os.path.join(root, "ref"),
            os.path.join(root, "a"), os.path.join(root, "b"), LABEL, report,
        ])
        return (code, [] if code == 2 else get(report).splitlines())


def judgement_file(g, label, result="PASS", digest=None, judge="j" * 64, commit="cd"):
    """The text of a judgement as the verdict reads it (no positions: the verdict skips them)."""
    return (
        "PR-MLX-2 judgement\ncheckpoint_label %s\nweights_digest %s\nsetting gather-sdpa\n"
        "commit %s\njudge_sha256 %s\ncases_sha256 aa\ncheckpoint_result %s\n"
        % (label, digest if digest is not None else g.WEIGHTS_DIGEST[label], commit, judge, result)
    )


REFUSED_DIGEST = "is of weights digest"
REFUSED_JUDGE = "were made by different versions of the judge"
REFUSED_NO_JUDGE = "states no judge_sha256"
REFUSALS = (REFUSED_DIGEST, REFUSED_JUDGE, REFUSED_NO_JUDGE)


def verdict_of(g, texts):
    """(exit status, the name of the refusal it printed, or all it printed) of a verdict over
    judgements of these texts."""
    with tempfile.TemporaryDirectory() as root:
        paths = []
        for i, text in enumerate(texts):
            p = os.path.join(root, "j%d.txt" % i)
            put(p, text)
            paths.append(p)
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            try:
                code = g.main(["pr_mlx2", "verdict"] + paths)
            except Exception as e:  # a planted fault may make the verdict fall over; that is an outcome
                return 99, "crashed: " + type(e).__name__
        said = err.getvalue()
        return code, next((k for k in REFUSALS if k in said), said)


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

    # One float32 logit far from the 64 is mirrored about the stepwise half-precision value, so
    # every figure the judge recomputes from the rows (e_mean, d, the order) stays what the text
    # states and only the file's digest can tell that the file changed.
    d = Data(g)

    def corrupt_r32(root):
        p = os.path.join(root, "ref", "%s-one.R32.f32" % LABEL)
        rows = np.fromfile(p, dtype="<f4").reshape(g.ROWS, V)
        t = d.id_at("one", 0, 5000)
        was, mid = float(rows[0, t]), float(d.s["one"][0][t])
        rows[0, t] = np.float32(2.0 * mid - was)
        assert float(rows[0, t]) != was and abs(mid - float(rows[0, t])) == abs(mid - was)
        rows.astype("<f4").tofile(p)

    out["refused: float32 logits changed after the reference"] = run(g, d, after=corrupt_r32)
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

    # Added by the independent review (evidence/review/mlx-executor-R15.txt, part 5): the
    # boundaries and refusals its own planted faults passed through unnoticed.
    every = [(ci, row) for ci in range(len(g.CASES)) for row in range(g.ROWS)]
    out["148 of 297 decided"] = run(g, Data(g, tie_rows=set(every[:149])))
    out["149 of 297 decided"] = run(g, Data(g, tie_rows=set(every[:148])))

    # Two equal reference logits at ranks 63 and 64: the lower id is the 64th, and an error
    # of ours on the higher id is outside gate 2.
    d = Data(g)
    a, b = d.id_at("new-a", 12, 63), d.id_at("new-a", 12, 64)
    lo, hi = min(a, b), max(a, b)
    for t in (lo, hi):
        for rows in (d.r, d.s, d.o, d.x):
            rows["new-a"][12][t] = np.float32(-5.0625)
    d.x["new-a"][12][hi] = np.float32(-5.0)
    out["equal reference logits at the edge of the 64"] = run(g, d)

    # Two equal largest logits of ours at the last row: the lower id is ours.
    d = Data(g)
    first = d.id_at("p1-256", 32, 0)
    other = next(t for t in (d.id_at("p1-256", 32, k) for k in range(100, V)) if t > first)
    d.x["p1-256"][32][other] = d.x["p1-256"][32][first]
    out["two equal largest of ours at the last row"] = run(g, d)

    # The gap equals the margin exactly (d = 1/32, m = 1/8): a near tie with two candidates,
    # and ours, at exactly twice d from the reference on both, takes the second.
    d = Data(g)
    low, high, t30 = d.id_at("one", 15, 0), d.id_at("one", 15, 1), d.id_at("one", 15, 30)
    assert low < high
    for rows in (d.r, d.s, d.o, d.x):
        rows["one"][15][low] = np.float32(19.875)
        rows["one"][15][high] = np.float32(20.0)
        rows["one"][15][t30] = np.float32(-5.0)
    d.s["one"][15][t30] = np.float32(-4.96875)
    d.x["one"][15][low] = np.float32(19.9375)
    d.x["one"][15][high] = np.float32(19.9375)
    out["gap equal to the margin, ours takes the second"] = run(g, d)

    def nudge_margin(text):
        head, sep, rest = text.partition(" m ")
        value, sep2, tail = rest.partition(" ")
        return head + sep + "%.17g" % np.nextafter(float(value), 1e9) + sep2 + tail

    out["refused: the margin in the reference text is not four times d"] = run(
        g, Data(g), edit_reference=nudge_margin
    )
    out["refused: the reference ran another case file"] = run(
        g, Data(g), edit_reference=lambda t: t.replace("cases_sha256 ", "cases_sha256 f", 1)
    )

    def edit_b(old, new):
        def after(root):
            p = os.path.join(root, "b", "%s-ours.txt" % LABEL)
            text = get(p)
            assert text.count(old) >= 1
            put(p, text.replace(old, new, 1))
        return after

    out["refused: runs A and B are of different commits"] = run(
        g, Data(g), after=edit_b("commit cd", "commit ce")
    )
    out["refused: run B states another vocabulary"] = run(
        g, Data(g), after=edit_b("vocab %d" % V, "vocab %d" % (V + 1))
    )

    def flip(kind, case, side="a"):
        def after(root):
            p = os.path.join(root, side, "%s-%s.%s.f32" % (LABEL, case, kind))
            raw = bytearray(get(p, "rb"))
            raw[100] ^= 1
            put(p, bytes(raw))
        return after

    out["refused: logits of ours changed after the run"] = run(g, Data(g), after=flip("OURS", "new-a"))
    out["refused: joint logits changed after the run"] = run(g, Data(g), after=flip("JOINT", "p1-64"))

    def restate(field, with_margin):
        """The first position's `field` moved by one unit in the last place; with_margin keeps
        m at four times d, so only a recomputation from the logits can notice."""
        def edit(text):
            head, sep, rest = text.partition(" %s " % field)
            value, sep2, tail = rest.partition(" ")
            moved = float(np.nextafter(float(value), 1e9))
            out = head + sep + "%.17g" % moved + sep2 + tail
            if with_margin:
                head, sep, rest = out.partition(" m ")
                value, sep2, tail = rest.partition(" ")
                out = head + sep + "%.17g" % (4.0 * moved) + sep2 + tail
            return out
        return edit

    out["refused: the reference text states another d than its logits give"] = run(
        g, Data(g), edit_reference=restate("d", True)
    )
    out["refused: the reference text states another e_mean than its logits give"] = run(
        g, Data(g), edit_reference=restate("e_mean", False)
    )

    def flip_half(root):
        p = os.path.join(root, "ref", "%s-p1-64.O.f32" % LABEL)
        raw = bytearray(get(p, "rb"))
        raw[100] ^= 1
        put(p, bytes(raw))

    out["refused: half-precision logits changed after the reference"] = run(g, Data(g), after=flip_half)
    out["refused: the float32 pass did not return float32"] = run(
        g, Data(g),
        edit_reference=lambda t: t.replace("R32_output_dtype mlx.core.float32", "R32_output_dtype mlx.core.bfloat16", 1),
    )

    d = Data(g)
    was = g.lowest_argmax(d.x["chat-b02"][0])
    out["second run fed another id"] = run(
        g, d, after=edit_b("fed32 %d " % was, "fed32 %d " % ((was + 1) % V))
    )
    # I-2 (c): gate 7 reads both runs. Run B's joint rows differ from B's own solo rows while
    # A's equal A's, and B's solo rows are A's, so gate 5 holds and only gate 7 can tell.
    d = Data(g)
    d.joint_b = {k: v.copy() for k, v in d.x.items()}
    d.joint_b["p1-64"][5][0] += np.float32(1.0)
    out["joint of run B differs from its solo"] = run(g, d)
    out["refused: joint logits of run B changed after the run"] = run(
        g, Data(g), after=flip("JOINT", "chat-b02", "b")
    )

    # I-2 (b): the judgement states the sha256 of the judge's own file.
    _, lines = judged(g, Data(g))
    out["the judgement states the judge's own hash"] = (
        0, (), "judge_sha256 " + sha(get(SOURCE, "rb")) in lines
    )

    # I-2 (a) and (b) in the verdict, over judgements written by hand.
    def verdicts(**kw):
        return verdict_of(g, [judgement_file(g, "8bit", **kw), judgement_file(g, "4bit")])

    out["verdict: both checkpoints bound, one judge"] = verdict_of(
        g, [judgement_file(g, "8bit"), judgement_file(g, "4bit")]
    )
    out["verdict refused: 8bit judged on an unknown weights digest"] = verdicts(digest="ee" * 32)
    out["verdict refused: 8bit judged on the 4bit weights digest"] = verdicts(digest=g.WEIGHTS_DIGEST["4bit"])
    out["verdict refused: a judgement states no weights digest"] = verdict_of(
        g, [judgement_file(g, "8bit").replace("weights_digest", "weights_note", 1), judgement_file(g, "4bit")]
    )
    out["verdict refused: judgements by different judges"] = verdicts(judge="k" * 64)
    out["verdict refused: a judgement states no judge hash"] = verdict_of(
        g, [judgement_file(g, "8bit").replace("judge_sha256", "judge_note", 1), judgement_file(g, "4bit")]
    )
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
    "148 of 297 decided": (1, ("gate 6 not empty",), W2),
    "149 of 297 decided": (0, (), W2),
    "equal reference logits at the edge of the 64": (0, (), W2),
    "two equal largest of ours at the last row": (0, (), W2),
    "gap equal to the margin, ours takes the second": (0, (), W2),
    "refused: the margin in the reference text is not four times d": (2, (), ""),
    "refused: the reference ran another case file": (2, (), ""),
    "refused: runs A and B are of different commits": (2, (), ""),
    "refused: run B states another vocabulary": (2, (), ""),
    "refused: logits of ours changed after the run": (2, (), ""),
    "refused: joint logits changed after the run": (2, (), ""),
    "second run fed another id": (1, ("gate 5 same twice",), W2),
    "refused: the reference text states another d than its logits give": (2, (), ""),
    "refused: the reference text states another e_mean than its logits give": (2, (), ""),
    "refused: half-precision logits changed after the reference": (2, (), ""),
    "refused: the float32 pass did not return float32": (2, (), ""),
    "joint of run B differs from its solo": (0, (), "server_width 1"),
    "refused: joint logits of run B changed after the run": (2, (), ""),
    "the judgement states the judge's own hash": (0, (), True),
    "verdict: both checkpoints bound, one judge": (0, ""),
    "verdict refused: 8bit judged on an unknown weights digest": (2, REFUSED_DIGEST),
    "verdict refused: 8bit judged on the 4bit weights digest": (2, REFUSED_DIGEST),
    "verdict refused: a judgement states no weights digest": (2, REFUSED_DIGEST),
    "verdict refused: judgements by different judges": (2, REFUSED_JUDGE),
    "verdict refused: a judgement states no judge hash": (2, REFUSED_NO_JUDGE),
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
    ("joint always equal", 'if run["joint"][name] != run["sha"][name]:', "if False:"),
    ("the tenth is always required", "if r64[int(i)] - eleventh > m]", "if r64[int(i)] - eleventh > -1.0]"),
    ("float32 file not checked", 'if sha256_file(r_path) != rcases[name]["R32_sha256"]:', "if False:"),
    ("non-finite logits accepted", "if not np.isfinite(x).all():", "if False:"),
    ("reference not bound to run A", 'if rhead.get("ours_sha256") != sha256_file(a["path"]):', "if False:"),
    ("reference text not checked against its logits", "if q[key] != again[key]:", "if False:"),
    # The faults of the independent review (part 5 of the review record).
    ("equal logits ordered higher id first", 'return np.argsort(-row.astype(np.float64), kind="stable")',
     'return np.argsort(row.astype(np.float64), kind="stable")[::-1]'),
    ("gate 2 read over ours' 64 largest", '    head = np.array(q["head"], dtype=np.int64)\n', "    head = order(x)[:TOP]\n"),
    ("a candidate must be strictly inside the margin", "if r64[first] - r64[int(i)] <= m]",
     "if r64[first] - r64[int(i)] < m]"),
    ("margin of the reference text not checked", 'if q["m"] != 4.0 * q["d"]:', "if False:"),
    ("reference not bound to the case file", 'if rhead.get("cases_sha256") != cases_sha:', "if False:"),
    ("runs A and B may differ in commit", 'if a["head"][key] != b["head"][key]:', "if False:"),
    ("logits of ours not checked against the run's record", "        if got != shas[name]:\n", "        if False:\n"),
    ("second run's ids not compared", 'a["fed"][n] == b["fed"][n] and ', ""),
    ("joint logits not checked against the run's record",
     '            if sha256_file(j_path) != run["joint"][name]:\n', "            if False:\n"),
    ("one decided position too few passes", "g6 = 2 * decided >= total", "g6 = 2 * (decided + 1) >= total"),
    ("mean taken over the 64 only", "    mean = mean_abs(x, r)\n", "    mean = mean_abs(x[head], r[head])\n"),
    ("highest id among equal largest at the last row", "return int(np.argmax(x.astype(np.float64)))",
     "return int(x.size - 1 - np.argmax(x.astype(np.float64)[::-1]))"),
    ("vocabulary of a run not compared with the reference's",
     "if vocab_expected is not None and vocab != vocab_expected:", "if False:"),
    ("gate 2 bound is strict", 'g2 = worst <= 2.0 * q["d"]', 'g2 = worst < 2.0 * q["d"]'),
    ("bounds not recomputed from the reference's logits", "                if q[key] != bounds[key]:", "                if False:"),
    ("half-precision files not checked", 'if sha256_file(h_path) != rcases[name].get(arm + "_sha256"):', "if False:"),
    ("a float32 pass of any type accepted", 'if rhead.get("R32_output_dtype") != R32_DTYPE:', "if False:"),
    # The faults of I-2 (ONE_MIND.md row I-2), one per item and one more for the hash's source.
    ("labels not bound to their weights digests",
     'if f.get("weights_digest") != WEIGHTS_DIGEST[f["checkpoint_label"]]:', "if False:"),
    ("the judge's own hash not compared across the two judgements",
     'if len({f["judge_sha256"] for _, f in rows}) != 1:', "if False:"),
    ("gate 7 reads run A only", "for run, directory in ((a, dir_a), (b, dir_b)):",
     "for run, directory in ((a, dir_a),):"),
    ("the judgement does not state the judge's hash", '        "judge_sha256 " + sha256_file(__file__),\n', ""),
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

    def test_the_table_of_weights_digests_is_the_evidence(self):
        g = load()
        top = os.path.dirname(os.path.dirname(HERE))
        for label, want in g.WEIGHTS_DIGEST.items():
            text = get(os.path.join(top, "evidence", "weights", "m1", "%s-stdout.txt" % label))
            self.assertEqual(text.count("weights_digest=" + want + " "), 1, label)

    def test_a_verdict_needs_both_checkpoints_of_one_run(self):
        g = load()
        with tempfile.TemporaryDirectory() as root:
            def report(label, result, commit="cd"):
                p = os.path.join(root, "%s-%s.txt" % (label, commit))
                put(p, judgement_file(g, label, result, commit=commit))
                return p
            both = [report("8bit", "PASS"), report("4bit", "PASS")]
            self.assertEqual(g.main(["pr_mlx2", "verdict"] + both), 0)
            self.assertEqual(g.main(["pr_mlx2", "verdict", both[0], report("4bit", "FAIL", "ce")]), 2)
            self.assertEqual(g.main(["pr_mlx2", "verdict", both[0]]), 2)
            fail = report("4bit", "FAIL")
            self.assertEqual(g.main(["pr_mlx2", "verdict", both[0], fail]), 1)


if __name__ == "__main__":
    unittest.main()
