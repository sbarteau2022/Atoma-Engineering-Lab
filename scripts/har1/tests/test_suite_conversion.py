#!/usr/bin/env python3
"""Every function document of the pinned suite converts into an MCP tool
declaration; a sample entry's tool list is its documents' names; types
round-trip; the held-out functions of multi_turn_miss_func and their turn are
read from the entry.

Provenance: written in this repository (2026-12-20) for the shared PR-HAR-1
adapter. Needs the pinned suite (tests/suite_paths.py); no network.

Usage: HAR1_SUITE=... HAR1_SUITE_PYTHON=... python3 -I -B scripts/har1/tests/test_suite_conversion.py
"""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import suite_paths  # noqa: E402

SUITE = suite_paths.get()

import mcp_json  # noqa: E402
import offer_table  # noqa: E402

CATS = ("multi_turn_base", "multi_turn_miss_param", "multi_turn_long_context", "multi_turn_miss_func",
        "simple_python", "multiple", "parallel", "parallel_multiple")
# The only refusals the conversion itself makes (convert.py); everything else
# is the offer table's.
CONVERSION_KINDS = ("type 'any' has no faithful statement", "the document states no type",
                    "is not in the conversion table", "is not a type name", "the name is not 1 to 128",
                    "share this name after conversion")


class Conversion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inv = SUITE.bridge("inventory")

    def test_every_document_converts_or_is_refused_by_name(self):
        n, refused = 0, {}
        for cat in CATS:
            rows = self.inv["categories"][cat]
            self.assertTrue(rows, cat)
            for r in rows:
                self.assertGreater(r["tools"], 0, r["id"])
                for x in r["conversion_refusals"] + r["offer_refusals"]:
                    self.assertTrue(x.startswith("tool="), (r["id"], x))
                for x in r["conversion_refusals"]:
                    self.assertTrue(any(k in x for k in CONVERSION_KINDS), (r["id"], x))
                    refused.setdefault(r["id"], []).append(x)
                n += 1
        self.assertEqual(n, 4 * 200 + 400 + 3 * 200)
        # The four entries whose documents use 'any' (grep '"type": "any"' over the
        # suite's data files: simple_python 1, multiple 1, parallel_multiple 2).
        self.assertEqual(sorted(i for i, xs in refused.items() if any("'any'" in x for x in xs)),
                         ["multiple_181", "parallel_multiple_194", "parallel_multiple_57", "simple_python_109"])

    def check_entry(self, eid):
        d = SUITE.bridge("declare", eid)
        names = [doc["name"].replace(".", "_") for doc in d["docs"]]
        self.assertEqual([t["name"] for t in d["tools"]], names, eid)
        tm = d["type_map"]

        def same(doc_p, decl_p, where):
            t = doc_p.get("type")
            if t is None or t in d["refused_types"]:
                prop = where.split(":", 1)[1].split(".", 1)[1]
                self.assertTrue(any(f"property={prop!r}" in x for x in d["refusals"]), (where, d["refusals"]))
                return
            self.assertEqual(decl_p["type"], tm[t], where)
            if t == "float":
                self.assertEqual(decl_p["description"], doc_p.get("description", "") + d["float_note"], where)
            elif "description" in doc_p:
                self.assertEqual(decl_p["description"], doc_p["description"], where)
            for k, v in doc_p.items():
                if k not in ("type", "description", "properties", "items"):
                    self.assertEqual(decl_p[k], v, f"{where} keyword {k}")
            if "items" in doc_p:
                same(doc_p["items"], decl_p["items"], where + "[]")
            if "properties" in doc_p:
                for k, v in doc_p["properties"].items():
                    same(v, decl_p["properties"][k], f"{where}.{k}")

        for doc, tool in zip(d["docs"], d["tools"]):
            schema = tool["inputSchema"]
            self.assertEqual(tool["description"], doc["description"])
            self.assertEqual(schema["type"], "object")
            self.assertEqual(schema.get("required", []), doc["parameters"].get("required", []))
            self.assertEqual(list(schema["properties"]), list(doc["parameters"]["properties"]))
            for k, p in doc["parameters"]["properties"].items():
                same(p, schema["properties"][k], f"{eid}:{doc['name']}.{k}")
            # The declaration survives the MCP transport's JSON byte for byte.
            raw = mcp_json.dumps(tool)
            self.assertEqual(mcp_json.dumps(mcp_json.loads(raw)), raw)
        self.assertEqual(offer_table.check_input_schema(d["turns_tool"]["name"], d["turns_tool"]["inputSchema"]), [])
        return d

    def test_the_type_table_differs_from_the_suites_only_where_stated(self):
        d = SUITE.bridge("declare", "simple_python_0")
        for name, ours in d["type_map"].items():
            theirs = d["suite_type_map"].get(name)
            if theirs is not None:
                self.assertEqual(ours, theirs, name)
        # The suite sends 'any' as a string; this adapter refuses it.
        self.assertEqual(d["suite_type_map"].get("any"), "string")
        self.assertEqual(d["refused_types"], ["any"])

    def test_refused_entries_are_refused_for_what_they_hold(self):
        for eid, want in (("simple_python_109", "'any'"), ("multiple_181", "'any'"),
                          ("parallel_multiple_57", "'any'"), ("parallel_multiple_194", "'any'")):
            d = SUITE.bridge("declare", eid)
            self.assertTrue(any(want in x for x in d["refusals"]), (eid, d["refusals"]))

    def test_held_out_functions_and_their_turn_come_from_the_entry(self):
        rows = self.inv["categories"]["multi_turn_miss_func"]
        self.assertTrue(all(r["held_out"] for r in rows))
        for eid in (rows[0]["id"], rows[57]["id"], rows[199]["id"]):
            d = self.check_entry(eid)
            mf = d["missed_function"]
            self.assertEqual(sorted(int(k) + 1 for k in mf), sorted(int(k) for k in d["held_out"]), eid)
            held = [n for k in sorted(d["held_out"], key=int) for n in d["held_out"][k]]
            self.assertEqual([t["name"] for t in d["tools"]][-len(held):], held, eid)
            for k, names in d["held_out"].items():
                t = int(k)
                self.assertEqual(names, [x["name"].replace(".", "_") for x in mf[str(t - 1)]], eid)
                self.assertEqual(d["question"][t - 1], [], eid)
                self.assertEqual(d["turns"][t - 1], d["additional_prompt"], eid)

    def test_the_manifest_refuses_exactly_what_the_inventory_refuses(self):
        import os
        import subprocess
        import tempfile

        import adapter
        out = os.path.join(tempfile.mkdtemp(prefix="har1-pin-"), "MANIFEST")
        p = subprocess.run([sys.executable, "-I", "-B", adapter.__file__, "pin", "--suite", SUITE.dir,
                            "--suite-python", SUITE.python, "--suite-python-s", SUITE.python_s, "--out", out],
                           capture_output=True)
        self.assertEqual(p.returncode, 0, p.stderr.decode(errors="replace")[-1500:])
        man = adapter.read_manifest(out)
        want = {r["id"] for cat in CATS if cat not in adapter.EXCLUDED for r in self.inv["categories"][cat]
                if r["conversion_refusals"] or r["offer_refusals"]}
        self.assertEqual(set(man["conversion"]), want)
        with open(out, encoding="utf-8") as f:
            lines = f.read().splitlines()
        offer = {x.split()[1]: int(x.split()[2]) for x in lines if x.startswith("offer ")}
        for cat in CATS:
            rows = self.inv["categories"][cat]
            self.assertEqual(offer[cat], sum(1 for r in rows if not r["conversion_refusals"] and
                                             not r["offer_refusals"]), cat)
        held = [x for x in lines if x.startswith("held_out ")]
        self.assertEqual(len({x.split()[1] for x in held}), len(self.inv["categories"]["multi_turn_miss_func"]))
        self.assertTrue(all(x.split()[1].startswith("multi_turn_miss_func_") for x in held))

    def test_sample_entries(self):
        for eid in ("multi_turn_base_0", "multi_turn_miss_param_7", "multi_turn_long_context_15",
                    "simple_python_0", "multiple_3", "parallel_9", "parallel_multiple_12"):
            self.check_entry(eid)

    def test_every_multi_turn_class(self):
        seen = set()
        for r in self.inv["categories"]["multi_turn_base"]:
            if not set(r["involved_classes"]) <= seen:
                self.check_entry(r["id"])
                seen |= set(r["involved_classes"])
        self.assertEqual(len(seen), 8, seen)


if __name__ == "__main__":
    unittest.main()
