"""What `om-loop` can offer a model as a tool, restated as one table.

Provenance: written in this repository (2026-12-20) for the shared PR-HAR-1
adapter. It restates, keyword by keyword, the subset of JSON Schema that
`crates/om-harness-mcp/src/offer.rs` (`tool_offer`, the typed parameters) reads
at the commit this adapter pins, so that a function document the offer would
refuse is refused here first, by name, before any run. When the Rust offer
changes, this table changes with it and nothing else in the adapter does.

The subset (offer.rs module doc):
- the document: "type": "object"; optional "properties", "required" (names
  of declared properties), "additionalProperties": false; the annotations
  "description", "title", "$schema". Any other keyword is refused.
- every schema (a property, an object member, an array's items): "type", one
  of string, integer, number, boolean, array, object (a list of types or no
  type is refused); "description" (a string); "title" (a string) and
  "examples" (an array), read and dropped.
- string: "maxLength" (1 ..= 1048576) or "enum" (1 to 256 distinct strings of
  at most 1024 bytes), never both.
- integer: "minimum" / "maximum" (integers), or "enum" (1 to 256 distinct
  integers), never an enum beside a bound; minimum not above maximum.
- number: "minimum" / "maximum" (JSON numbers, inclusive); no enum.
- boolean: nothing more.
- array: "items" (required, one schema, checked the same way), "maxItems"
  and "minItems" (0 ..= 4096; maxItems at least 1, minItems not above it).
- object: with "properties": a closed object of typed members, "required"
  naming members, "additionalProperties" absent or false; without
  "properties": an unchecked object, "additionalProperties" absent or true,
  no "required".
- on a property or object member only (never inside items): "default" (a
  value of the property's own type; null is not), "format" (1 to 64 bytes
  of [A-Za-z0-9_-], on a string only), "optional" (a boolean that must
  disagree with being required: true only for a name required does not list).
- arrays and objects nest at most 4 deep below a parameter.

Standard library only.
"""
import math
import re
from decimal import Decimal

MAX_STRING_BYTES = 1 << 20
MAX_ARRAY_ITEMS = 4096
MAX_ENUM_VALUES = 256
MAX_ENUM_VALUE_BYTES = 1024
MAX_PARAM_NESTING = 4
MAX_NUMBER_BYTES = 64
MAX_EXPONENT_DIGITS = 6
# The bounds om-loop passes for what a schema leaves unstated
# (crates/om-harness-model/src/main.rs: tool_offer(listed, 16384, 1024)); a
# default is checked against them.
LOOP_STRING_BYTES = 16384
LOOP_ARRAY_ITEMS = 1024
MAX_UNCHECKED_DEPTH = 8
MAX_UNCHECKED_VALUES = 4096
TYPES = ("string", "integer", "number", "boolean", "array", "object")
_DOC_KEYS = ("type", "properties", "required", "additionalProperties", "description", "title", "$schema")
_FORMAT = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_I64 = (-(1 << 63), (1 << 63) - 1)
# Which keywords each type reads (beside type, description, title, examples).
_KEYWORDS = {
    "string": ("maxLength", "enum"),
    "integer": ("minimum", "maximum", "enum"),
    "number": ("minimum", "maximum"),
    "boolean": (),
    "array": ("items", "minItems", "maxItems"),
    "object": ("properties", "required", "additionalProperties"),
}
_MEMBER_ONLY = ("default", "format", "optional")


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool) and _I64[0] <= v <= _I64[1]


def _num_text(v):
    """The text of a JSON number as the schema wrote it (a Num keeps it; an
    int or float from json.load is shown by repr), or None for a value that is
    not a finite number."""
    if type(v).__name__ == "Num":
        return v.text
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return repr(v)


def _is_num(v):
    """A number om-ir's read_number takes: at most 64 bytes, an exponent of at
    most six significant digits."""
    t = _num_text(v)
    if t is None or len(t) > MAX_NUMBER_BYTES:
        return False
    m = re.fullmatch(r"-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?([0-9]+))?", t)
    return bool(m) and len((m.group(1) or "").lstrip("0")) <= MAX_EXPONENT_DIGITS


def _dec(v):
    return Decimal(_num_text(v))


def check_input_schema(tool, schema):
    """Every refusal of the offer for one tool, as strings naming the tool, the
    property path and the keyword. An empty list means the offer takes it."""
    out = []

    def no(path, what):
        out.append(f"tool={tool!r} property={path or '-'!r}: {what}")

    if not isinstance(schema, dict):
        no("", "the input schema is not an object")
        return out
    for k in schema:
        if k not in _DOC_KEYS:
            no("", f"keyword={k!r} is not read at the document level")
    if schema.get("type") != "object":
        no("", 'the input schema does not say "type": "object"')
    if "additionalProperties" in schema and schema["additionalProperties"] is not False:
        no("", "additionalProperties other than false")
    props = schema.get("properties", {})
    if not isinstance(props, dict):
        no("", "properties is not an object")
        return out
    _members(props, schema.get("required"), "", 0, no)
    return out


def _members(props, required, prefix, nesting, no):
    names = []
    if required is not None:
        if not isinstance(required, list) or not all(isinstance(x, str) for x in required):
            no(prefix, "required is not an array of strings")
            return
        names = required
    for n in names:
        if n not in props:
            no(f"{prefix}.{n}" if prefix else n, "required names a property the schema does not declare")
    for name, node in props.items():
        path = f"{prefix}.{name}" if prefix else name
        _schema(node, path, nesting, True, name in names, no)


def _value_of(kind, node, v):
    """Whether v is a value of the schema `node` (the check om-ir's
    tool_args::check_value makes of a default), shallowly for containers'
    own kind and recursively for their contents."""
    if kind == "string":
        if not isinstance(v, str):
            return False
        if "enum" in node:
            return v in node["enum"]
        return len(v.encode("utf-8")) <= node.get("maxLength", LOOP_STRING_BYTES)
    if kind == "integer":
        if not _is_int(v):
            return False
        if "enum" in node:
            return v in node["enum"]
        return node.get("minimum", _I64[0]) <= v <= node.get("maximum", _I64[1])
    if kind == "number":
        if not _is_num(v):
            return False
        x = _dec(v)
        return ("minimum" not in node or x >= _dec(node["minimum"])) and (
            "maximum" not in node or x <= _dec(node["maximum"]))
    if kind == "boolean":
        return isinstance(v, bool)
    if kind == "array":
        items = node.get("items", {})
        return isinstance(v, list) and len(v) <= node.get("maxItems", LOOP_ARRAY_ITEMS) and \
            len(v) >= node.get("minItems", 0) and all(_value_of(items.get("type"), items, x) for x in v)
    if kind == "object":
        if not isinstance(v, dict):
            return False
        if "properties" not in node:
            return _unchecked(v)
        props = node["properties"]
        req = node.get("required", [])
        return all(k in props for k in v) and all(k in v for k in req) and \
            all(_value_of(props[k].get("type"), props[k], x) for k, x in v.items())
    return False


def _unchecked(v):
    """om-ir tool_args `unchecked`: at most 8 deep (the map itself depth 1, a
    list or map is refused below depth 8) and at most 4096 values; numbers
    must read."""
    count = [0]

    def walk(x, depth):
        count[0] += 1
        if count[0] > MAX_UNCHECKED_VALUES:
            return False
        if isinstance(x, (list, dict)):
            if depth > MAX_UNCHECKED_DEPTH:
                return False
            vals = x.values() if isinstance(x, dict) else x
            return all(walk(y, depth + 1) for y in vals)
        if isinstance(x, (int, float)) and not isinstance(x, bool):
            return _is_num(x)
        return x is None or isinstance(x, (str, bool)) or type(x).__name__ == "Num" and _is_num(x)

    return walk(v, 1)


def _schema(node, path, nesting, member, required, no):
    if not isinstance(node, dict):
        no(path, "a property's schema is not an object")
        return
    kind = node.get("type")
    if kind is None:
        no(path, "a property states no type")
        return
    if not isinstance(kind, str) or kind not in TYPES:
        no(path, f"type={kind!r} is not one of {', '.join(TYPES)}")
        return
    for k, v in node.items():
        if k == "type":
            continue
        if k == "description":
            if not isinstance(v, str):
                no(path, "description is not a string")
        elif k == "title" and isinstance(v, str):
            pass
        elif k == "examples" and isinstance(v, list):
            pass
        elif k in _MEMBER_ONLY and member:
            pass
        elif k in _KEYWORDS[kind]:
            pass
        else:
            no(path, f"keyword={k!r} is not read on a {kind}" + ("" if member or k not in _MEMBER_ONLY else
                                                                  " inside items"))
    if kind in ("array", "object") and nesting >= MAX_PARAM_NESTING:
        no(path, "arrays and objects nest deeper than 4 below a parameter")
    if kind == "string":
        if "maxLength" in node:
            if not _is_int(node["maxLength"]) or not 1 <= node["maxLength"] <= MAX_STRING_BYTES:
                no(path, "maxLength is not an integer in 1 ..= 1048576")
            if "enum" in node:
                no(path, "enum beside maxLength")
        if "enum" in node:
            _enum(node["enum"], path, lambda x: isinstance(x, str) and len(x.encode("utf-8")) <= MAX_ENUM_VALUE_BYTES,
                  no)
    elif kind == "integer":
        for b in ("minimum", "maximum"):
            if b in node and not _is_int(node[b]):
                no(path, f"{b} is not an integer")
        if "enum" in node:
            if "minimum" in node or "maximum" in node:
                no(path, "enum beside a bound")
            _enum(node["enum"], path, _is_int, no)
        elif _is_int(node.get("minimum", 0)) and _is_int(node.get("maximum", 0)) and \
                node.get("minimum", _I64[0]) > node.get("maximum", _I64[1]):
            no(path, "minimum is above maximum")
    elif kind == "number":
        for b in ("minimum", "maximum"):
            if b in node and not _is_num(node[b]):
                no(path, f"{b} is not a JSON number of at most 64 bytes with an exponent of at most six digits")
        if _is_num(node.get("minimum")) and _is_num(node.get("maximum")) and \
                _dec(node["minimum"]) > _dec(node["maximum"]):
            no(path, "minimum is above maximum")
    elif kind == "array":
        if "items" not in node:
            no(path, "an array states no items")
        for b in ("minItems", "maxItems"):
            if b in node and (not _is_int(node[b]) or not 0 <= node[b] <= MAX_ARRAY_ITEMS):
                no(path, f"{b} is outside 0 ..= 4096")
        mx, mn = node.get("maxItems", LOOP_ARRAY_ITEMS), node.get("minItems", 0)
        if _is_int(mx) and _is_int(mn) and (mx == 0 or mn > mx):
            no(path, "item bounds are not 0 <= minItems <= maxItems, 1 <= maxItems")
        if "items" in node:
            _schema(node["items"], path + "[]", nesting + 1, False, False, no)
    elif kind == "object":
        add = node.get("additionalProperties")
        if add is not None and not isinstance(add, bool):
            no(path, "additionalProperties is a schema")
        if "properties" in node:
            if add is True:
                no(path, "additionalProperties true beside properties")
            if not isinstance(node["properties"], dict):
                no(path, "properties is not an object")
            else:
                _members(node["properties"], node.get("required"), path, nesting + 1, no)
        elif "required" in node:
            no(path, "required on an object with no properties")
    if member:
        if "default" in node and not _value_of(kind, node, node["default"]):
            no(path, f"default={node['default']!r} is not a value of its property's type ({kind})")
        if "format" in node:
            f = node["format"]
            if not isinstance(f, str) or not _FORMAT.match(f):
                no(path, "format is not 1 to 64 bytes of [A-Za-z0-9_-]")
            elif kind != "string":
                no(path, "format on a property that is not a string")
        if "optional" in node:
            o = node["optional"]
            if not isinstance(o, bool):
                no(path, "optional is not a boolean")
            elif o == required:
                no(path, f"optional={o} disagrees with required={required}")


def _enum(values, path, ok, no):
    if not isinstance(values, list) or not 1 <= len(values) <= MAX_ENUM_VALUES:
        no(path, "enum is not a list of 1 to 256 values")
        return
    seen = []
    for v in values:
        if not ok(v):
            no(path, f"enum value {v!r} is not of its property's type")
        elif v in seen:
            no(path, f"enum lists {v!r} twice")
        seen.append(v)
