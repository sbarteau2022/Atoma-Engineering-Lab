#!/usr/bin/env python3
"""Tests of scripts/checks/crate_map.py: the parts rule, and the reading of Rust paths behind the map.

Each case under `Reading` was a wrong edge, a missed edge or a wrong count found by the review of 2026-12-24.

  python3 -I -B scripts/checks/tests/test_crate_map.py

Provenance: written in this repository (2026-12-24). Consumer: the scripts job of the CI gate.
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

    def test_a_named_crossing_admits_that_edge_alone_and_never_outlives_it(self):
        cross = {**PARTS, "harness": {"may_use": ["base"], "crates": ["har"],
                                      "crossings": [{"from": "har", "to": "eng", "why": "one governor"}]}}
        self.assertEqual(cm.check_domains(crates(har=["eng"]), cross)["har"], "harness")
        self.assertIn("eng (engine) depends on har (harness)", self.refused(crates(har=["eng"], eng=["har"]), cross))
        self.assertIn("a crossing no dependency uses: har -> eng", self.refused(crates(), cross))
        bare = {**PARTS, "harness": {"may_use": ["base"], "crates": ["har"],
                                     "crossings": [{"from": "har", "to": "eng"}]}}
        self.assertIn("a crossing gives no reason", self.refused(crates(har=["eng"]), bare))
        elsewhere = {**PARTS, "harness": {"may_use": ["base"], "crates": ["har"],
                                          "crossings": [{"from": "eng", "to": "har", "why": "x"}]}}
        self.assertIn("a crossing's crate is not in this part: eng", self.refused(crates(eng=["har"]), elsewhere))

    def test_a_crate_in_no_part_in_two_or_gone_is_refused(self):
        self.assertIn("new is in no part", self.refused({**crates(), "new": {"deps": [], "dev": []}}))
        two = {**PARTS, "harness": {"may_use": ["base"], "crates": ["har", "eng"]}}
        self.assertIn("eng is in two parts", self.refused(crates(), two))
        gone = {**PARTS, "harness": {"may_use": ["base"], "crates": ["har", "old"]}}
        self.assertIn("not in the workspace: old", self.refused(crates(), gone))

    def test_a_package_outside_the_workspace_that_depends_on_a_crate_is_refused_however_far(self):
        def lock(**deps):
            return {"package": [{"name": n, "version": "0.1.0", "dependencies": d} for n, d in deps.items()]}
        ws = {"eng": "0.1.0", "har": "0.1.0"}
        self.assertEqual(cm.outside_edges(lock(eng=["geo"], har=["eng"], geo=["num 1.0.0"], num=[]), ws), [])
        self.assertEqual(cm.outside_edges({"package": [{"name": "num", "version": "0.1.0"}]}, ws), [])
        # har -> bridge -> inner -> eng: the manifests of the workspace show only `bridge`.
        two = cm.outside_edges(lock(har=["bridge"], bridge=["inner"], inner=["eng"], eng=[]), ws)
        self.assertEqual(two, ["inner is outside the workspace and depends on eng: no part can be checked through it"])
        self.assertEqual(len(cm.outside_edges(lock(bridge=["eng 0.1.0"]), ws)), 1)

    def test_a_package_that_borrows_a_crates_name_is_still_outside(self):
        ws = {"eng": "0.1.0", "har": "0.1.0"}
        path = {"name": "har", "version": "0.9.0", "dependencies": ["eng"]}
        self.assertEqual(len(cm.outside_edges({"package": [path]}, ws)), 1)
        registry = {"name": "har", "version": "0.1.0", "source": "registry+https://example.invalid", "dependencies": ["eng"]}
        self.assertEqual(len(cm.outside_edges({"package": [registry]}, ws)), 1)
        # The other way round: naming the borrowed package is no edge to the crate.
        self.assertEqual(cm.outside_edges({"package": [{"name": "num", "version": "1.0.0", "dependencies": ["eng 0.9.0"]}]}, ws), [])

    def test_a_crate_named_only_through_anothers_reexport_is_refused(self):
        def c(deps=(), dev=()):
            return {"deps": list(deps), "dev": list(dev)}
        hidden = {"model": c(["mcp"]), "mcp": c(["json"]), "json": c()}
        self.assertEqual(cm.hidden_edges(hidden, {("model", "json"): {"mcp"}, ("model", "mcp"): {"mcp"}, ("json", "json"): {"mcp"}}),
                         ["model names items of json through mcp and does not depend on json: an edit to json would not test model"])
        for direct in (c(["mcp", "json"]), c(["mcp"], ["json"])):
            self.assertEqual(cm.hidden_edges({**hidden, "model": direct}, {("model", "json"): {"mcp"}}), [])

    def test_a_test_seam_a_served_build_could_have_is_refused(self):
        ws = {"har": "0.1.0", "coord": "0.1.0"}

        def pkg(name, features=None, **deps):
            return {"name": name, "features": features or {},
                    "dependencies": [{"name": "har", "kind": k, "features": f} for k, f in deps.values()]}
        seam = {"test-seam": []}
        # As the workspace has it: off by default, on only through dev-dependencies (a crate's own, or a user's).
        ok = [pkg("har", seam, own=("dev", ["test-seam"])), pkg("coord", a=(None, []), b=("dev", ["test-seam"]))]
        self.assertEqual(cm.seam_edges(ok, ws), [])
        self.assertEqual(cm.seam_edges([pkg("har", {"test-seam": [], "default": ["test-seam"]})], ws),
                         ["har: the feature default turns on test-seam"])
        self.assertEqual(cm.seam_edges([pkg("har", {"test-seam": [], "default": ["std"], "std": ["test-seam"]})], ws),
                         ["har: the feature std turns on test-seam"])
        self.assertEqual(cm.seam_edges([pkg("coord", a=(None, ["test-seam"]))], ws),
                         ["coord turns on test-seam of har in a normal dependency: only a dev-dependency may"])
        self.assertEqual(cm.seam_edges([pkg("coord", a=("build", ["test-seam"]))], ws),
                         ["coord turns on test-seam of har in a build dependency: only a dev-dependency may"])
        for through in ("har/test-seam", "har?/test-seam"):
            self.assertEqual(cm.seam_edges([pkg("coord", {"crash": [through]}, a=(None, []))], ws),
                             [f"coord: the feature crash turns on {through}"])
        # A feature of the same name on a package outside the workspace is not ours to rule on.
        self.assertEqual(cm.seam_edges([{"name": "coord", "features": {}, "dependencies": [{"name": "ext", "kind": None, "features": ["test-seam"]}]}], ws), [])

    def test_build_dependencies_count_and_dev_ones_do_not(self):
        meta = '{"packages": [%s]}' % ", ".join(
            '{"name": "%s", "version": "0.1.0", "manifest_path": "%s/crates/%s/Cargo.toml", "targets": [], "features": {}, "dependencies": [%s]}'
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

    def test_a_reexport_the_file_itself_uses_is_a_use(self):
        kind = [("a", ["ir", "Kind"])]
        self.assertEqual(self.paths("pub use crate::ir::Kind;\nfn f(k: Kind) {}"), kind)
        self.assertEqual(self.paths("pub use crate::ir::{Kind, Other};\nfn f() -> Kind { Kind::A }"), kind)
        self.assertEqual(self.paths("pub use crate::ir::run;\nfn f() { run() }"), [("a", ["ir", "run"])])
        for none in ("pub use crate::ir::Kind;", "pub use crate::ir::run;\nmod run;\nfn f(run: u8) { x.run() }",
                     "pub use crate::ir::Kind;\npub use lib_b::Kind as K;"):
            self.assertEqual(self.paths(none), [], none)

    def test_a_module_brought_in_by_use_is_followed(self):
        m = cm.Modules(self.IDENTS)
        m.mods["a"] = {("agent",), ("agent", "slice")}
        code = "use crate::agent; use crate::agent::slice as s; use crate::agent::Type; fn f() { agent::slice::g(); s::h(); Type::i() }"
        bound = m.bound("a", [], code)
        self.assertEqual(bound, {"agent": ("a", ["agent"]), "s": ("a", ["agent", "slice"])})
        got = self.paths(code, bound=bound)
        self.assertEqual(got[3:], [("a", ["agent", "slice", "g"]), ("a", ["agent", "slice", "h"])])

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
        self.assertEqual(m.homes("a", ["Jail", "new"]), [("b", ("tree",), ["Jail", "new"])])
        for path, home in ((["replay_loop"], ("a", ("agent", "replay"))), (["Log"], ("a", ("agent", "log"))),
                           (["agent", "Own"], ("a", ("agent",))), (["Jail", "new"], ("b", ("tree",))),
                           (["jail", "tree", "Jail"], ("b", ("tree",))), (["nothing"], ("a", ()))):
            self.assertEqual([h[:2] for h in m.homes("a", path)], [home], path)

    def test_both_cfg_arms_of_a_reexport_count(self):
        m = cm.Modules(self.IDENTS)
        m.mods["b"] = {("store",), ("absent",)}
        m.read("b", [], '#[cfg(feature = "")] pub use store::open; #[cfg(not(feature = ""))] pub use absent::open;')
        self.assertEqual(m.homes("b", ["open"]), [("b", ("store",), ["open"]), ("b", ("absent",), ["open"])])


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

    def test_a_dependency_is_weighed_by_items_not_by_paths(self):
        # `Entry`, `Entry::new` and `open` are two items; two constants of one nested module are two as well.
        self.assertEqual(self.map["om-hosted"]["imports"]["om-memory"], ["entry::Entry", "store::Memory", "store::open"])
        self.assertIn("ir::regulator::Mode", self.map["om-server"]["imports"]["om-regulator"])

    def test_a_module_the_crate_root_calls_says_so(self):
        cands = {c["unit"]: c for c in self.map["om-code"]["candidates"]}
        for u in ("rust", "c_family"):
            if u in cands:
                self.assertIn("(root)", cands[u]["own_root"])


if __name__ == "__main__":
    unittest.main()
