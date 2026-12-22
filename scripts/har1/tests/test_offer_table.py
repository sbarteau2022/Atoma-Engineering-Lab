#!/usr/bin/env python3
"""The offer table against the cases offer.rs's own tests state, and the
driver's pieces that need no suite: canonical JSON, the log, the interval.

Provenance: written in this repository (2026-12-20) for the shared PR-HAR-1
adapter. Needs no suite and no network.

Usage: python3 -I -B scripts/har1/tests/test_offer_table.py
"""
import math
import os
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import adapter  # noqa: E402
import adapter_log  # noqa: E402
import mcp_json  # noqa: E402
import offer_table  # noqa: E402
import proxy  # noqa: E402


def offered(schema):
    return offer_table.check_input_schema("t", mcp_json.plain(mcp_json.loads(schema)))


def refused(schema, want):
    out = offered(schema)
    return bool(out) and any(want in x for x in out) and all(x.startswith("tool='t'") for x in out)


def refused_x(schema, want):
    return refused('{"type":"object","properties":{"x":%s}}' % schema, want)


def one_ok(schema):
    return offered('{"type":"object","properties":{"x":%s}}' % schema) == []


class OfferTable(unittest.TestCase):
    """The cases of offer.rs's own tests (crates/om-harness-mcp/src/offer.rs,
    mod tests), one assertion per case, in its order."""

    def test_the_three_types_and_unstated_bounds(self):
        ok = ('{"type":"object","properties":{"z":{"type":"boolean"},"a":{"type":"string","maxLength":7,'
              '"description":"the a"},"m":{"type":"integer","minimum":-2,"maximum":9}},"required":["a","m"],'
              '"additionalProperties":false}')
        self.assertEqual(offered(ok), [])
        self.assertEqual(offered('{"type":"object","properties":{"s":{"type":"string"},"n":{"type":"integer"}}}'),
                         [])
        self.assertEqual(offered('{"type":"object"}'), [])

    def test_what_the_loop_cannot_check_is_refused_by_name(self):
        self.assertTrue(refused('{"type":"array"}', 'does not say "type": "object"'))
        self.assertTrue(refused('{"properties":{}}', 'does not say "type"'))
        self.assertTrue(refused('{"type":"object","additionalProperties":true}', "additionalProperties other"))
        self.assertTrue(refused('{"type":"object","oneOf":[]}', "keyword='oneOf'"))
        self.assertTrue(refused('{"type":"object","optional":["x"]}', "keyword='optional'"))
        self.assertTrue(refused_x('{"type":["string","null"]}', "property='x'"))
        self.assertTrue(refused_x('{"type":"float"}', "type='float'"))
        self.assertTrue(refused_x('{"type":"dict"}', "type='dict'"))
        self.assertTrue(refused_x('{"type":"integer","maxLength":3}', "keyword='maxLength'"))
        self.assertTrue(refused_x('{"type":"string","maxLength":0}', "maxLength is not an integer in 1"))
        self.assertTrue(refused_x('{"type":"integer","minimum":5,"maximum":1}', "minimum is above"))
        self.assertTrue(refused_x('{"type":"integer","minimum":1.5}', "minimum is not an integer"))
        self.assertTrue(refused('{"type":"object","properties":{"x":{"type":"string"}},"required":["y"]}',
                                "property='y'"))
        self.assertTrue(refused_x('{}', "states no type"))
        for kw in ("pattern", "minLength", "anyOf", "$ref", "const", "exclusiveMinimum"):
            self.assertTrue(refused_x('{"type":"string","%s":1}' % kw, "keyword=%r" % kw), kw)

    def test_a_number_keeps_its_bounds(self):
        self.assertTrue(one_ok('{"type":"number","minimum":-0.5,"maximum":1e3}'))
        self.assertTrue(one_ok('{"type":"number"}'))
        self.assertTrue(one_ok('{"type":"number","minimum":3}'))
        self.assertTrue(refused_x('{"type":"number","minimum":2,"maximum":1.5}', "minimum is above"))
        self.assertTrue(refused_x('{"type":"number","maximum":"1"}', "a JSON number"))
        self.assertTrue(refused_x('{"type":"number","maximum":1e1000000}', "a JSON number"))
        self.assertTrue(refused_x('{"type":"number","enum":[1.5]}', "keyword='enum'"))
        self.assertTrue(refused_x('{"type":"number","exclusiveMaximum":1}', "keyword='exclusiveMaximum'"))

    def test_an_enum(self):
        self.assertTrue(one_ok('{"type":"string","enum":["b","a"],"description":"pick"}'))
        self.assertTrue(one_ok('{"type":"integer","enum":[3,-1]}'))
        self.assertTrue(refused_x('{"type":"string","enum":[]}', "not a list of 1 to 256"))
        self.assertTrue(refused_x('{"type":"string","enum":"a"}', "not a list of 1 to 256"))
        self.assertTrue(refused_x('{"type":"string","enum":["a",1]}', "not of its property's type"))
        self.assertTrue(refused_x('{"type":"integer","enum":[1,1.5]}', "not of its property's type"))
        self.assertTrue(refused_x('{"type":"string","enum":["a","a"]}', "twice"))
        self.assertTrue(refused_x('{"type":"integer","enum":[2,2]}', "twice"))
        self.assertTrue(refused_x('{"type":"string","enum":["a"],"maxLength":3}', "enum beside maxLength"))
        self.assertTrue(refused_x('{"type":"integer","enum":[1],"minimum":0}', "enum beside a bound"))
        self.assertTrue(refused_x('{"type":"boolean","enum":[true]}', "keyword='enum'"))
        many = ",".join('"v%d"' % i for i in range(257))
        self.assertTrue(refused_x('{"type":"string","enum":[%s]}' % many, "not a list of 1 to 256"))
        self.assertTrue(refused_x('{"type":"string","enum":["%s"]}' % ("a" * 1025), "not of its property's type"))

    def test_an_array(self):
        self.assertTrue(one_ok('{"type":"array","items":{"type":"number","description":"a reading"},'
                               '"minItems":1,"maxItems":3}'))
        self.assertTrue(one_ok('{"type":"array","items":{"type":"string"}}'))
        self.assertTrue(refused_x('{"type":"array"}', "an array states no items"))
        self.assertTrue(refused_x('{"type":"array","items":{"type":"string"},"minItems":4,"maxItems":3}',
                                  "item bounds"))
        self.assertTrue(refused_x('{"type":"array","items":{"type":"string"},"maxItems":0}', "item bounds"))
        self.assertTrue(refused_x('{"type":"array","items":{"type":"string"},"maxItems":4097}', "outside 0 ..= 4096"))
        self.assertTrue(refused_x('{"type":"array","items":{"type":"string","default":"a"}}',
                                  "property='x[]': keyword='default'"))
        self.assertTrue(refused_x('{"type":"array","items":{"type":"string","format":"uri"}}', "keyword='format'"))
        self.assertTrue(refused_x('{"type":"array","items":[{"type":"string"}]}', "property='x[]'"))
        self.assertTrue(refused_x('{"type":"array","items":{"type":"string"},"uniqueItems":true}',
                                  "keyword='uniqueItems'"))

    def test_an_object(self):
        self.assertTrue(one_ok('{"type":"object","properties":{"lon":{"type":"number"},'
                               '"lat":{"type":"number","default":0}},"required":["lon"]}'))
        for ok in ('{"type":"object"}', '{"type":"object","additionalProperties":true}',
                   '{"type":"object","additionalProperties":false}', '{"type":"object","properties":{}}'):
            self.assertTrue(one_ok(ok), ok)
        self.assertTrue(refused_x('{"type":"object","properties":{"a":{"type":"string"}},'
                                  '"additionalProperties":true}', "additionalProperties true beside properties"))
        self.assertTrue(refused_x('{"type":"object","additionalProperties":{"type":"string"}}',
                                  "additionalProperties is a schema"))
        self.assertTrue(refused_x('{"type":"object","required":["a"]}', "required on an object with no properties"))
        self.assertTrue(refused_x('{"type":"object","properties":{"a":{"type":"string"}},"required":["b"]}',
                                  "property='x.b'"))
        self.assertTrue(refused_x('{"type":"object","properties":{"a":{"type":"set"}}}',
                                  "property='x.a': type='set'"))
        self.assertTrue(refused_x('{"type":"object","patternProperties":{}}', "keyword='patternProperties'"))

    def test_nesting_is_bounded_at_four(self):
        deep = '{"type":"string"}'
        for _ in range(4):
            deep = '{"type":"array","items":%s}' % deep
        self.assertTrue(one_ok(deep))
        deeper = '{"type":"array","items":%s}' % deep
        self.assertTrue(refused_x(deeper, "property='x[][][][]': arrays and objects nest deeper than 4"))
        objects = '{"type":"object"}'
        for _ in range(4):
            objects = '{"type":"object","properties":{"o":%s}}' % objects
        self.assertTrue(refused_x(objects, "property='x.o.o.o.o'"))

    def test_a_default_must_be_of_its_type(self):
        for ok in ('{"type":"string","default":"metric","description":"units"}', '{"type":"number","default":2.50}',
                   '{"type":"array","items":{"type":"integer"},"default":[3,1]}',
                   '{"type":"object","default":{"b":1,"a":null}}'):
            self.assertTrue(one_ok(ok), ok)
        for bad in ('{"type":"string","default":null}', '{"type":"integer","maximum":3,"default":4}',
                    '{"type":"string","enum":["a"],"default":"b"}', '{"type":"string","maxLength":2,"default":"abc"}',
                    '{"type":"array","items":{"type":"integer"},"maxItems":1,"default":[1,2]}',
                    '{"type":"integer","default":1.0}', '{"type":"boolean","default":"false"}',
                    '{"type":"string","default":"%s"}' % ("a" * (offer_table.LOOP_STRING_BYTES + 1))):
            self.assertTrue(refused_x(bad, "is not a value of its property's type"), bad[:80])
        nest = "{}"
        for _ in range(8):
            nest = '{"k":%s}' % nest
        self.assertTrue(refused_x('{"type":"object","default":%s}' % nest, "is not a value"))

    def test_format_and_optional(self):
        self.assertTrue(one_ok('{"type":"string","format":"date-time"}'))
        self.assertTrue(refused_x('{"type":"integer","format":"int32"}', "format on a property that is not a string"))
        self.assertTrue(refused_x('{"type":"string","format":"a b"}', "not 1 to 64 bytes"))
        self.assertTrue(refused_x('{"type":"string","format":1}', "not 1 to 64 bytes"))
        self.assertTrue(one_ok('{"type":"string","optional":true}'))
        self.assertTrue(refused_x('{"type":"string","optional":false}', "optional=False disagrees"))
        self.assertTrue(refused_x('{"type":"string","optional":"yes"}', "optional is not a boolean"))
        self.assertTrue(refused('{"type":"object","properties":{"x":{"type":"string","optional":true}},'
                                '"required":["x"]}', "optional=True disagrees with required=True"))
        self.assertEqual(offered('{"type":"object","properties":{"x":{"type":"string","optional":false}},'
                                 '"required":["x"]}'), [])
        self.assertTrue(one_ok('{"type":"string","title":"X","examples":["a","b"]}'))
        self.assertTrue(refused_x('{"type":"string","examples":"a"}', "keyword='examples'"))
        self.assertTrue(refused_x('{"type":"string","title":1}', "keyword='title'"))

    def test_a_suite_style_schema_is_offered_whole(self):
        self.assertEqual(offered(
            '{"type":"object","properties":{"destination":{"type":"string","description":"where"},'
            '"distance":{"type":"number","description":"km"},"waypoints":{"type":"array","items":{"type":"number"},'
            '"description":"stops"},"options":{"type":"object","properties":{"avoid_tolls":{"type":"boolean",'
            '"default":false}},"description":"opts"},"metadata":{"type":"object","description":"anything",'
            '"default":{}},"mode":{"type":"string","enum":["drive","walk"],"default":"drive"},"retries":'
            '{"type":"integer","default":3}},"required":["destination","distance"]}'), [])


class CanonicalJson(unittest.TestCase):
    def test_canonical_form(self):
        self.assertEqual(mcp_json.dumps(mcp_json.loads(b'{ "b" : 1.0, "a":[true,null,"x\\ny\\u0001\\u00e9"] }')),
                         '{"a":[true,null,"x\\ny\\u0001é"],"b":1.0}'.encode())
        self.assertEqual(mcp_json.dumps(mcp_json.loads(b'{"n":1e5}')), b'{"n":1e5}')
        with self.assertRaises(ValueError):
            mcp_json.loads(b'{"a":1,"a":2}')
        with self.assertRaises(ValueError):
            mcp_json.loads(b'{"a":NaN}')


class Log(unittest.TestCase):
    def test_round_trip_and_tamper(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "log")
        w = adapter_log.Writer(p)
        w.event("call", [("turn", 1), ("tool", "cd")], [("args", b'{"folder":"x"}')])
        w.event("close")
        w.close()
        ev = adapter_log.read(p)
        self.assertEqual([e["kind"] for e in ev], ["call", "close"])
        self.assertEqual(ev[0]["args"], b'{"folder":"x"}')
        self.assertEqual(ev[0]["args_sha256"], adapter_log.sha(b'{"folder":"x"}'))
        with self.assertRaises(FileExistsError):
            adapter_log.Writer(p)  # a log is written once
        with open(p, "rb") as f:
            data = f.read().replace(b"7b22", b"7b23", 1)
        with open(p, "wb") as f:
            f.write(data)
        with self.assertRaises(adapter_log.LogError):
            adapter_log.read(p)
        with self.assertRaises(adapter_log.LogError):
            w2 = adapter_log.Writer(os.path.join(d, "l2"))
            w2.event("x", [("k", "has space")])


class Interval(unittest.TestCase):
    def test_clopper_pearson_upper(self):
        # k = 0: the upper bound is 1 - (alpha/2)^(1/n) in closed form.
        for n in (10, 20, 58, 200):
            self.assertAlmostEqual(adapter.clopper_pearson_upper(0, n), 1 - 0.025 ** (1 / n), places=9)
        # k = n - 1: P(X <= n-1) = 1 - p^n = 0.025.
        self.assertAlmostEqual(adapter.clopper_pearson_upper(9, 10), 0.975 ** (1 / 10), places=9)
        self.assertEqual(adapter.clopper_pearson_upper(5, 5), 1.0)
        self.assertTrue(math.isclose(adapter.clopper_pearson_upper(3, 20), 0.3789, abs_tol=1e-4))


class ToolOptions(unittest.TestCase):
    def test_held_out_functions_are_offered_from_their_turn(self):
        self.assertEqual(adapter.mcp_tool_args(["cd", "ls"], {}), ["--mcp-tool", "cd", "--mcp-tool", "ls"])
        self.assertEqual(adapter.mcp_tool_args(["cd", "ls", "mv"], {3: ["ls"], 2: ["mv"]}),
                         ["--mcp-tool", "cd", "--mcp-tool-from-turn", "ls=3", "--mcp-tool-from-turn", "mv=2"])
        with self.assertRaises(adapter.AdapterError):
            adapter.mcp_tool_args(["cd"], {1: ["cd"]})
        with self.assertRaises(adapter.AdapterError):
            adapter.mcp_tool_args(["cd"], {2: ["rm"]})
        with self.assertRaises(adapter.AdapterError):
            adapter.mcp_tool_args(["cd"], {2: ["cd"], 3: ["cd"]})


class RelayAnswer(unittest.TestCase):
    def test_usage_and_calls(self):
        body = (b'{"choices":[{"message":{"tool_calls":[{"function":{"name":"cd","arguments":"{\\"folder\\":\\"a\\"}"}}]}}],'
                b'"usage":{"prompt_tokens":11,"completion_tokens":3}}')
        self.assertEqual(proxy._read_answer(body, "application/json"), ((11, 3), [["cd", '{"folder":"a"}']]))
        self.assertEqual(proxy._read_answer(b'{"choices":[{"message":{"content":"hi"}}]}', "application/json"),
                         (None, []))
        self.assertEqual(proxy._read_answer(b"nope", "text/plain"), (None, []))


if __name__ == "__main__":
    unittest.main()
