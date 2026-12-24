#!/usr/bin/env python3
"""Tests of scripts/checks/crate_map.py: the parts rule, and the reading of Rust paths behind the map.

Each case under `Reading` was a wrong edge, a missed edge or a wrong count found by the review of 2026-12-24.

  python3 -I -B scripts/checks/tests/test_crate_map.py

Provenance: written in this repository (2026-12-24). Consumer: the scope job of the CI gate.
"""

import contextlib
import importlib.util
import io
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve()
spec = importlib.util.spec_from_file_location("crate_map", HERE.parents[1] / "crate_map.py")
cm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cm)

PARTS = {
    "base": {"may_use": [], "crates": ["ir"]},
    "engine": {"may_use": ["base"], "crates": ["eng"]},
    "harness": {"may_use": ["base"], "crates": ["har"]},
}


def crates(**deps):
    return {c: {"deps": deps.get(c, []), "dev": []} for c in ("ir", "eng", "har")}


class Parts(unittest.TestCase):
    def refused(self, crates_, parts=PARTS):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as e:
            cm.check_domains(crates_, parts)
        self.assertNotEqual(e.exception.code, 0)
        return err.getvalue()

    def test_allowed_edges_pass(self):
        self.assertEqual(cm.check_domains(crates(eng=["ir"], har=["ir"]), PARTS), {"ir": "base", "eng": "engine", "har": "harness"})

    def test_crossing_edges_are_refused_both_ways(self):
        self.assertIn("har (harness) depends on eng (engine)", self.refused(crates(har=["eng"])))
        self.assertIn("eng (engine) depends on har (harness)", self.refused(crates(eng=["har"])))
        self.assertIn("ir (base) depends on eng (engine)", self.refused(crates(ir=["eng"])))

    def test_a_crate_in_no_part_in_two_or_gone_is_refused(self):
        self.assertIn("new is in no part", self.refused({**crates(), "new": {"deps": [], "dev": []}}))
        two = {**PARTS, "harness": {"may_use": ["base"], "crates": ["har", "eng"]}}
        self.assertIn("eng is in two parts", self.refused(crates(), two))
        gone = {**PARTS, "harness": {"may_use": ["base"], "crates": ["har", "old"]}}
        self.assertIn("not in the workspace: old", self.refused(crates(), gone))

    def test_an_outside_crate_that_names_a_workspace_crate_is_refused(self):
        ws = {"eng", "har"}
        self.assertEqual(cm.outside_edges({"third_party/geo": {"dependencies": {"num": "1"}}}, ws), [])
        for man in ({"dependencies": {"eng": {"path": "x"}}},
                    {"build-dependencies": {"eng": {"path": "x"}}},
                    {"dependencies": {"alias": {"package": "eng", "path": "x"}}},
                    {"target": {"cfg(unix)": {"dependencies": {"eng": {"path": "x"}}}}}):
            self.assertEqual(len(cm.outside_edges({"third_party/bridge": man}, ws)), 1, man)

    def test_build_dependencies_count_and_dev_ones_do_not(self):
        meta = '{"packages": [%s]}' % ", ".join(
            '{"name": "%s", "manifest_path": "%s/crates/%s/Cargo.toml", "targets": [], "features": {}, "dependencies": [%s]}'
            % (n, cm.ROOT, n, ", ".join('{"name": "%s", "kind": %s}' % d for d in deps))
            for n, deps in (("a", [("b", '"build"'), ("c", '"dev"'), ("d", "null"), ("cc", '"build"')]), ("b", []), ("c", []), ("d", [])))
        real = subprocess.run
        cm.subprocess.run = lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=meta)
        try:
            a = cm.load_crates()["a"]
        finally:
            cm.subprocess.run = real
        self.assertEqual((a["deps"], a["dev"], a["ext"]), (["b", "d"], ["c"], ["cc"]))


class Reading(unittest.TestCase):
    IDENTS = {"lib_a": "a", "lib_b": "b"}

    def paths(self, code, here=(), children=(), own="a", **kw):
        return cm.paths_in(cm.strip_comments(code), list(here), set(children), self.IDENTS, own, **kw)

    def test_strings_and_comments_are_not_code(self):
        for lit in ('"crate::no::x"', 'r"crate::no::x"', 'r#"a"crate::no::x"#', 'b"crate::no::x"', 'br"\\"', 'br#"\\" crate::no::x"#',
                    'cr"\\"', "'\"'", "b'\"'", "/* /* */ crate::no::x */ 0", "// crate::no::x\n 0"):
            self.assertEqual(self.paths(f'let a = {lit}; crate::yes::f(); let b = "crate::no::y";'), [("a", ["yes", "f"])], lit)
        self.assertEqual(self.paths("fn f<'a>(x: &'a str) { crate::yes::f() }"), [("a", ["yes", "f"])])

    def test_use_trees(self):
        self.assertEqual(self.paths("use crate::{x::{self, y::Z as W}, q::*};"), [("a", ["x"]), ("a", ["x", "y", "Z"]), ("a", ["q", "*"])])
        self.assertEqual(self.paths("use lib_b::m::T;"), [("b", ["m", "T"])])

    def test_super_counts_from_the_inline_module(self):
        code = "use super::one::A; mod tests { use super::super::two::B; use super::{three, super::four}; }"
        self.assertEqual(self.paths(code, ["p", "q"]),
                         [("a", ["p", "one", "A"]), ("a", ["p", "two", "B"]), ("a", ["p", "q", "three"]), ("a", ["p", "four"])])

    def test_a_bare_child_module_is_a_use_and_a_reexport_is_not(self):
        self.assertEqual(self.paths("pub use kid::K; fn f() { kid::g() }", children=["kid"]), [("a", ["kid", "g"])])
        self.assertEqual(self.paths("other::g()", children=["kid"]), [])

    def test_crate_in_a_file_outside_src_is_not_the_library(self):
        self.assertEqual(self.paths("use crate::helper::h; use lib_a::m::f;", own=None), [("a", ["m", "f"])])

    def test_test_items_are_cut_and_nothing_else(self):
        code = ("fn a() { x.unwrap() }\n#[cfg(test)]\nfn t<A, B>(q: [u8; 2]) -> A { y.unwrap() }\nfn b() { z.expect() }\n"
                "#[cfg(all(test, target_os = \"\"))]\nmod tests { fn c() { w.unwrap() } }\n#[cfg(not(test))]\nfn d() {}\n"
                "struct S { #[cfg(test)] hook: u32, kept: u32 }\n#[cfg(test)]\nuse crate::gone;\nfn e() {}\n")
        left = cm.without_tests(code)
        self.assertEqual(left.count("\n"), code.count("\n"))
        for gone in ("y.unwrap", "w.unwrap", "hook", "gone"):
            self.assertNotIn(gone, left)
        for kept in ("x.unwrap", "z.expect", "fn d", "kept", "fn e"):
            self.assertIn(kept, left)

    def test_a_path_is_followed_through_reexports_to_the_module_that_defines_it(self):
        m = cm.Modules(self.IDENTS)
        m.mods["a"] = {("agent",), ("agent", "replay"), ("agent", "log")}
        m.mods["b"] = {("tree",)}
        m.read("a", [], "pub use agent::{replay_loop, Log}; pub use lib_b::{self as jail, Jail};")
        m.read("a", ["agent"], "pub use replay::replay_loop; pub use self::log::*; pub struct Own;")
        m.read("a", ["agent", "replay"], "pub fn replay_loop() {}")
        m.read("a", ["agent", "log"], "pub struct Log;")
        m.read("b", [], "pub use tree::Jail;")
        m.read("b", ["tree"], "pub struct Jail;")
        for path, home in ((["replay_loop"], ("a", ("agent", "replay"))), (["Log"], ("a", ("agent", "log"))),
                           (["agent", "Own"], ("a", ("agent",))), (["Jail", "new"], ("b", ("tree",))),
                           (["jail", "tree", "Jail"], ("b", ("tree",))), (["nothing"], ("a", ()))):
            self.assertEqual(m.home("a", path), home, path)


class Tree(unittest.TestCase):
    """The map of this tree, on edges confirmed by hand."""

    @classmethod
    def setUpClass(cls):
        import json
        out = subprocess.run([sys.executable, "-I", "-B", str(HERE.parents[1] / "crate_map.py"), "--json"], stdout=subprocess.PIPE, check=True)
        cls.map = json.loads(out.stdout)

    def test_uses_through_nested_and_cross_crate_reexports(self):
        self.assertIn("om-harness-model", self.map["om-harness"]["units"]["agent::replay"]["named_by_crates"])
        self.assertIn("om-harness-model", self.map["om-jail"]["units"]["tree"]["named_by_crates"])

    def test_a_module_the_crate_root_calls_says_so(self):
        cands = {c["unit"]: c for c in self.map["om-code"]["candidates"]}
        for u in ("rust", "c_family"):
            if u in cands:
                self.assertIn("(root)", cands[u]["own_root"])


if __name__ == "__main__":
    unittest.main()
