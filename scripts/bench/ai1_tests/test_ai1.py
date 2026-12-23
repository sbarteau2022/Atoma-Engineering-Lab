#!/usr/bin/env python3
"""Checks and planted faults of the PR-AI-1 runner and reader, scripts/bench/ai1_*.py.

Provenance: written in this repository, packet INT-6, 2026-12-22.

Usage: python3 -I -B scripts/bench/ai1_tests/test_ai1.py

The rows these cases read are inputs made here to drive the reader's rules. They are not measurements. The last case
runs a real om-server on the reference executor when AI1_SERVER and AI1_TOKENIZER_DIR name one and the real tokenizer
files (branch fixtures/qwen35-tokenizer); it says so when it does not run.
"""
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import ai1_client  # noqa: E402
import ai1_read  # noqa: E402
import ai1_run  # noqa: E402
import ai1_sway  # noqa: E402

BLOCK = """<!-- PREREG:PR-AI-1:BEGIN -->
- **Arms.** G: a grid over the values (`max_running` from 1 to the fit; edge threads).
- **Rule.** A is within the margin in a cell if its decode tok/s is within %s%% of the better of G and R.
- **Falsifier.** A is worse than the better of G and R by more than %s%% in any cell at concurrency >= 4.
<!-- PREREG:PR-AI-1:END -->
"""
SET_10 = BLOCK % ("10", "10")
UNSET = BLOCK % ("⟨owner⟩", "⟨owner⟩")
CELL = (4000, 4)


def requests(run, gap_ns, cell=CELL):
    """The client rows of one cell of one run: 256 tokens, a chunk every gap_ns."""
    return [{"label": "%s %d %d" % (run, *cell), "stream": k, "status": 200, "done": True, "finish": "length",
             "usage": {"completion_tokens": 256}, "chunks": 256, "sent_ns": 0,
             "chunk_ns": [1000 + i * gap_ns for i in range(256)]} for k in range(cell[1])]


def run_row(name, phase, arm, setting, **more):
    row = {"run": name, "phase": phase, "arm": arm, "seed": None, "round": 0, "setting": setting, "cells": [list(CELL)],
           "started": True, "exit": 0, "oom": False, "peak_bytes": 100, "wall_s": 2.0, "listen_s": 1.0,
           "client_failures": []}
    row.update(more)
    return row


def sitting(a1_gap, best_gap, mode="sitting", rounds=5, extra=()):
    """A whole sitting: tuning settings 1 and 2, the grid's best is width 2, five R seeds, scoring rounds."""
    env = {"mode": mode, "engine": "mlx", "memory_budget_bytes": 1000, "rounds": rounds, "cells": [list(CELL)],
           "commit": "c", "machine": "m"}
    runs, raw = [], []

    def add(name, gap, *args, **more):
        runs.append(run_row(name, *args, **more))
        raw.extend(requests(name, gap))

    add("t-G-1", best_gap * 2, "tune", "G", {"width": 1})
    add("t-G-2", best_gap, "tune", "G", {"width": 2})
    for seed in ai1_run.SEEDS:
        add("t-R%d-0" % seed, best_gap * 2, "tune", "R", {"width": 1}, seed=seed)
    for r in range(rounds):
        add("s%d-A1" % r, a1_gap, "score", "A1", {}, round=r)
        add("s%d-D" % r, best_gap * 2, "score", "D", {"width": 4}, round=r)
        add("s%d-G" % r, best_gap, "score", "G", {"width": 2}, round=r)
        for seed in ai1_run.SEEDS:
            add("s%d-R%d" % (r, seed), best_gap * 2, "score", "R", {"width": 1}, round=r, seed=seed)
    for name, gap, row in extra:
        runs.append(row)
        raw.extend(requests(name, gap))
    return env, runs, raw


def argv(mode, engine):
    """A command line that passes every check of `arguments` but the one a case is about."""
    named = ["--%s=x" % n for n in ("server", "model", "tokenizer-dir", "out", "tuning", "scoring")]
    return [mode, *named, "--engine=" + engine, "--sizes=1,2,3,4", "--concurrency=1,2,4,8,16", "--fit=1",
            "--memory-budget=1", "--rounds=5"]


def regap(raw, run, gap_ns):
    """Gives every request of one run another chunk gap."""
    for d in raw:
        if d["label"].split()[0] == run:
            d["chunk_ns"] = [1000 + i * gap_ns for i in range(256)]


class Search(unittest.TestCase):
    def test_the_grid_is_every_width_up_to_the_fit_by_every_edge_thread_count(self):
        space = ai1_run.space(3, 2)
        self.assertEqual(len(space), 6)
        self.assertEqual({(s["width"], s["edge_threads"]) for s in space}, {(w, t) for w in (1, 2, 3) for t in (1, 2)})

    def test_random_search_makes_as_many_runs_as_the_grid_in_each_of_five_seeds(self):
        space = ai1_run.space(4, 8)
        draws = {seed: ai1_run.draws(space, seed) for seed in ai1_run.SEEDS}
        self.assertEqual(len(draws), 5)
        for seed, got in draws.items():
            self.assertEqual(len(got), len(space))
            self.assertEqual(got, ai1_run.draws(space, seed), "a seed is its own replay")
            self.assertTrue(all(s in space for s in got))
        self.assertEqual(len({json.dumps(v) for v in draws.values()}), 5)

    def test_workloads_that_share_text_are_refused(self):
        tuning = bytes(range(256)) * 8
        scoring = b"".join(b"%06d " % i for i in range(400))
        ai1_run.disjoint(tuning, scoring)
        with self.assertRaisesRegex(SystemExit, "share"):
            ai1_run.disjoint(tuning, scoring[:900] + tuning[300:500] + scoring[900:])

    def test_the_flags_of_a_setting_are_the_servers_own(self):
        self.assertEqual(ai1_run.flags("mlx", {}), [])
        self.assertEqual(ai1_run.flags("mlx", {"width": 3, "edge_threads": 2}),
                         ["--max-running", "3", "--edge-threads", "2"])
        self.assertEqual(ai1_run.flags("reference", {"width": 4}), ["--ref-max-running", "4"])

    def test_check_is_the_reference_engine_and_a_sitting_is_mlx(self):
        for mode, engine in (("check", "mlx"), ("sitting", "reference")):
            with self.assertRaisesRegex(SystemExit, "check runs --engine reference"):
                ai1_run.arguments(argv(mode, engine))

    def test_a_sitting_on_a_changed_tree_is_refused(self):
        for module, name, answer in ((ai1_read, "margin", 10.0),
                                     (ai1_run, "git", " M scripts/bench/ai1_run.py")):
            self.addCleanup(setattr, module, name, getattr(module, name))
            setattr(module, name, lambda *_, answer=answer: answer)
        with self.assertRaisesRegex(SystemExit, "the tree has changes"):
            ai1_run.arguments(argv("sitting", "mlx"))


class Sway(unittest.TestCase):
    ENV = {"commit": "c", "machine": "m", "rounds": 2, "new_tokens": 256}

    def test_the_settings_are_the_default_the_doubling_widths_and_the_learned_one(self):
        self.assertEqual(ai1_sway.settings(5, "f"), {"default": {}, "w2": {"width": 2}, "w4": {"width": 4},
                                                     "learned": {"width": 4, "width_costs": "f"}})
        self.assertIn("w8", ai1_sway.settings(8, "f"))
        with self.assertRaisesRegex(SystemExit, "least width"):
            ai1_sway.settings(1, "f")
        self.assertEqual(ai1_run.flags("mlx", {"width_costs": "f"}),
                         ["--sched-policy", "fcfs-lane+width", "--width-costs", "f"])

    def test_the_sway_is_best_over_worst_and_a_failed_run_is_named_not_counted(self):
        runs, raw = [], []
        for r in (0, 1):
            for arm, gap in (("default", 2000000), ("w1", 4000000), ("w2", 1000000)):
                name = "r%d-%s" % (r, arm)
                runs.append(run_row(name, "tune", arm, {}, round=r, exit=1 if name == "r1-w2" else 0))
                raw += requests(name, gap)
        said = ai1_sway.read(self.ENV, runs, raw)
        self.assertIn("sway: w2 is 300.0% over w1", said)
        self.assertIn("LEFT OUT r1-w2: started True, exit 1", said)
        self.assertIn("against default by round: -50.0% -50.0%", said)
        self.assertIn("against default by round: +100.0%\n", said)


class Margin(unittest.TestCase):
    def test_the_blank_is_unset_and_a_number_is_read(self):
        self.assertIsNone(ai1_read.margin(UNSET))
        self.assertEqual(ai1_read.margin(SET_10), 10.0)

    def test_two_different_margins_are_refused(self):
        with self.assertRaisesRegex(SystemExit, "margin"):
            ai1_read.margin(BLOCK % ("10", "20"))

    def test_the_block_in_this_tree_has_no_margin_yet(self):
        self.assertIsNone(ai1_read.margin((HERE.parents[1] / "ONE_MIND.md").read_text()))


class Verdict(unittest.TestCase):
    def test_no_verdict_while_the_margin_is_unset(self):
        out = ai1_read.read(*sitting(1_000_000, 1_000_000), UNSET)
        self.assertIn("VERDICT REFUSED: the margin", out)
        self.assertNotIn("VERDICT:", out)
        self.assertIn("Not checked: heat and power state", out)

    def test_no_verdict_from_a_runner_check(self):
        out = ai1_read.read(*sitting(1_000_000, 1_000_000, mode="check"), SET_10)
        self.assertIn("VERDICT REFUSED: a runner check", out)

    def test_no_verdict_while_the_block_searches_an_axis_the_server_does_not_expose(self):
        block = SET_10.replace("edge threads)", "edge threads; `token_budget` 128)")
        out = ai1_read.read(*sitting(1_000_000, 1_000_000), block)
        self.assertIn("VERDICT REFUSED: PR-AI-1 still searches token_budget", out)

    def test_the_block_amended_with_the_stated_sentences_is_judged(self):
        sentences = " ".join(sentence for _, sentence in ai1_read.NOT_EXPOSED)
        block = SET_10.replace("edge threads).", "edge threads). " + sentences)
        self.assertIn("VERDICT: NOT FALSIFIED", ai1_read.read(*sitting(1_000_000, 1_000_000), block))

    def test_within_and_outside_the_margin(self):
        out = ai1_read.read(*sitting(1_000_000, 1_000_000), SET_10)
        self.assertIn("VERDICT: NOT FALSIFIED", out)
        self.assertIn("WITHIN", out)
        out = ai1_read.read(*sitting(1_500_000, 1_000_000), SET_10)
        self.assertIn("VERDICT: FALSIFIED", out)
        self.assertIn("OUTSIDE", out)

    def test_the_margin_is_a_share_of_the_better_arm(self):
        # 5 percent slower is inside 10 percent; 20 percent slower is not.
        self.assertIn("VERDICT: NOT FALSIFIED", ai1_read.read(*sitting(1_052_000, 1_000_000), SET_10))
        self.assertIn("VERDICT: FALSIFIED", ai1_read.read(*sitting(1_250_000, 1_000_000), SET_10))

    def test_an_interval_across_the_floor_shows_nothing(self):
        env, runs, raw = sitting(1_000_000, 1_000_000)
        for run in ("s3-A1", "s4-A1"):
            regap(raw, run, 1_250_000)
        out = ai1_read.read(env, runs, raw, SET_10)
        self.assertIn("95% [0.800, 1.000]", out)
        self.assertIn("VERDICT: NOT SHOWN", out)

    def test_a_cell_under_four_at_once_does_not_decide(self):
        env, runs, raw = sitting(1_500_000, 1_000_000)
        env["cells"] = [[4000, 1]]
        for run in runs:
            run["cells"] = [[4000, 1]]
        raw = [dict(d, label=d["label"][:-1] + "1") for d in raw if d["stream"] == 0]
        out = ai1_read.read(env, runs, raw, SET_10)
        self.assertIn("OUTSIDE", out)
        self.assertIn("VERDICT: NOT FALSIFIED", out)

    def test_the_source_drivers_values_are_not_the_denominator(self):
        env, runs, raw = sitting(1_000_000, 1_000_000)
        for r in range(5):
            regap(raw, "s%d-D" % r, 500_000)
        out = ai1_read.read(env, runs, raw, SET_10)
        self.assertIn("A1 over G:", out)
        self.assertIn("VERDICT: NOT FALSIFIED", out)

    def test_each_random_seed_chooses_from_its_own_runs(self):
        fast = run_row("t-R2-1", "tune", "R", {"width": 3}, seed=2)
        env, runs, raw = sitting(1_000_000, 1_000_000, extra=[("t-R2-1", 10_000, fast)])
        rows = ai1_read.by_run(raw)
        self.assertEqual(ai1_read.choose(env, runs, rows, "R", 1)[CELL], {"width": 1})
        self.assertEqual(ai1_read.choose(env, runs, rows, "R", 2)[CELL], {"width": 3})

    def test_fewer_than_five_rounds_judge_no_cell(self):
        out = ai1_read.read(*sitting(1_000_000, 1_000_000, rounds=4), SET_10)
        self.assertIn("VERDICT REFUSED: 4 rounds", out)

    def test_a_budget_breach_of_a1_falsifies_and_is_listed(self):
        env, runs, raw = sitting(1_000_000, 1_000_000)
        next(r for r in runs if r["run"] == "s3-A1")["peak_bytes"] = 1001
        out = ai1_read.read(env, runs, raw, SET_10)
        self.assertIn("s3-A1: peak 1001 bytes is over the stated budget 1000", out)
        self.assertIn("VERDICT: FALSIFIED (memory)", out)

    def test_an_out_of_memory_run_of_a1_falsifies_and_is_listed(self):
        env, runs, raw = sitting(1_000_000, 1_000_000)
        next(r for r in runs if r["run"] == "s1-A1")["oom"] = True
        out = ai1_read.read(env, runs, raw, SET_10)
        self.assertIn("s1-A1: out of memory", out)
        self.assertIn("VERDICT: FALSIFIED (memory)", out)

    def test_an_unread_peak_shows_no_budget_and_gives_no_verdict(self):
        env, runs, raw = sitting(1_000_000, 1_000_000)
        next(r for r in runs if r["run"] == "s0-A1")["peak_bytes"] = None
        out = ai1_read.read(env, runs, raw, SET_10)
        self.assertIn("VERDICT REFUSED: A1 is not shown to stay inside the budget", out)

    def test_a_faster_setting_over_budget_or_out_of_memory_is_not_chosen(self):
        for more in ({"peak_bytes": 2000}, {"oom": True}, {"exit": -9}):
            over = ("t-G-3", 10_000, run_row("t-G-3", "tune", "G", {"width": 3}, **more))
            env, runs, raw = sitting(1_000_000, 1_000_000, extra=[over])
            choice = ai1_read.choose(env, runs, ai1_read.by_run(raw), "G", None)
            self.assertEqual(choice[CELL], {"width": 2}, more)
        fast = ("t-G-3", 10_000, run_row("t-G-3", "tune", "G", {"width": 3}))
        env, runs, raw = sitting(1_000_000, 1_000_000, extra=[fast])
        self.assertEqual(ai1_read.choose(env, runs, ai1_read.by_run(raw), "G", None)[CELL], {"width": 3})

    def test_a_scoring_run_of_another_setting_than_the_tuned_one_is_refused(self):
        env, runs, raw = sitting(1_000_000, 1_000_000)
        next(r for r in runs if r["run"] == "s2-G")["setting"] = {"width": 1}
        with self.assertRaisesRegex(SystemExit, "s2-G"):
            ai1_read.read(env, runs, raw, SET_10)

    def test_a_run_whose_request_rows_are_missing_is_refused_not_dropped(self):
        env, runs, raw = sitting(1_000_000, 1_000_000)
        raw = [d for d in raw if d["label"] != "s0-A1 4000 4"]
        with self.assertRaisesRegex(SystemExit, "s0-A1"):
            ai1_read.read(env, runs, raw, SET_10)

    def test_a_run_that_did_not_start_is_listed(self):
        env, runs, raw = sitting(1_000_000, 1_000_000)
        runs.append(run_row("t-G-9", "tune", "G", {"width": 9}, started=False, exit=1, peak_bytes=None))
        out = ai1_read.read(env, runs, raw, SET_10)
        self.assertIn("t-G-9: did not start", out)


class Client(unittest.TestCase):
    def test_the_reference_wire_is_read_as_the_server_wrote_it(self):
        lines = [b"event: engine\n", b'data: {"kind":"reference-executor"}\n', b"\n", b"event: token\n",
                 b'data: {"t":[7,8]}\n', b"\n", b"event: done\n",
                 b'data: {"reason":"length","tokens":2,"prefix_hit_tokens":0}\n', b"\n", b""]
        got = []
        wire = ai1_client.Translated(iter(lines).__next__)
        while line := wire.readline():
            if line.startswith(b"data: "):
                got.append(line[6:].strip())
        self.assertEqual(got[-1], b"[DONE]")
        read = [json.loads(x) for x in got[:-1]]
        self.assertEqual(read[1]["choices"], [{"text": "7 8"}])
        self.assertEqual(read[2]["usage"], {"completion_tokens": 2})
        self.assertEqual(read[2]["choices"], [{"finish_reason": "length"}])


def tiny_folder(real, out):
    """The folder of tests/common `tiny_qwen_folder`: the real Qwen3.5 template and added tokens over the 256 byte
    pieces, a three-layer config and a 16-byte weight file, so the reference executor serves text routes."""
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rest = [b for b in range(256) if b not in keep]
    alphabet = [chr(b) if b in keep else chr(256 + rest.index(b)) for b in range(256)]
    t = json.loads((real / "tokenizer.json").read_text())
    t["model"]["vocab"] = {c: i for i, c in enumerate(alphabet)}
    t["model"]["merges"] = []
    for i, added in enumerate(t["added_tokens"]):
        added["id"] = 256 + i
    out.mkdir()
    (out / "tokenizer.json").write_text(json.dumps(t))
    for name in ("tokenizer_config.json", "chat_template.jinja"):
        (out / name).write_bytes((real / name).read_bytes())
    (out / "config.json").write_text(json.dumps({
        "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 32, "num_hidden_layers": 3,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "vocab_size": 256 + len(t["added_tokens"]),
        "intermediate_size": 64, "rope_theta": 10000.0, "rms_norm_eps": 1e-6, "tie_word_embeddings": True,
        "torch_dtype": "float32", "max_position_embeddings": 4096}))
    header = b'{"model.embed_tokens.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}'
    weights = bytes((i * 7 + 1) % 256 for i in range(16))
    (out / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + weights)


@unittest.skipUnless(os.environ.get("AI1_SERVER") and os.environ.get("AI1_TOKENIZER_DIR"),
                     "not run: AI1_SERVER and AI1_TOKENIZER_DIR are not both set")
class EndToEnd(unittest.TestCase):
    def test_the_runner_drives_a_real_reference_server_through_every_arm(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            model = d / "tiny"
            tiny_folder(pathlib.Path(os.environ["AI1_TOKENIZER_DIR"]), model)
            (d / "tune").write_bytes(b"".join(b"tune %05d. " % i for i in range(400)))
            (d / "score").write_bytes(b"".join(b"score %05d; " % i for i in range(400)))
            r = subprocess.run([sys.executable, "-I", "-B", str(HERE / "ai1_run.py"), "check",
                                "--server", os.environ["AI1_SERVER"], "--engine", "reference", "--model", str(model),
                                "--tokenizer-dir", str(model), "--out", str(d / "out"), "--tuning", str(d / "tune"),
                                "--scoring", str(d / "score"), "--sizes", "64", "--concurrency", "1", "--fit", "2",
                                "--memory-budget", "2000000000", "--rounds", "1"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("VERDICT REFUSED: a runner check", r.stdout)
            self.assertIn("breaches and failures (0)", r.stdout)
            # The ids answered depend on the prompt, so tuning and scoring text give different ones.
            said = {"t": set(), "s": set()}
            for row in map(json.loads, (d / "out" / "raw.jsonl").open()):
                said[row["label"][0]].add(row["text"].replace(" ", ""))
            self.assertFalse(said["t"] & said["s"], "a scoring run read the tuning text")
            arms = {(x["phase"], x["arm"]) for x in map(json.loads, (d / "out" / "runs.jsonl").open())}
            self.assertEqual(arms, {("tune", "G"), ("tune", "R"), ("score", "A1"), ("score", "D"), ("score", "G"),
                                    ("score", "R")})


if __name__ == "__main__":
    unittest.main()
