"""JSON as the MCP edge of `om-loop` writes it: canonical compact form.

Provenance: written in this repository (2026-12-20) for the shared PR-HAR-1
adapter, after `crates/om-harness-mcp/src/json.rs` (`canonical`,
`write_string`); no code is carried. The canonical form has no whitespace,
object members sorted by the UTF-8 bytes of their keys, numbers exactly as
written (1.0 and 1 stay different), and strings escaped as write_string
escapes them: \\" \\\\ \\b \\f \\n \\r \\t, other characters below 0x20 as
\\u00xx, everything else as its own UTF-8.

`loads` keeps every number's text (class Num), so `dumps(loads(b))` is the
canonical form of b without rewriting any value. Duplicate keys are refused,
as the Rust parser refuses them.

Standard library only. This JSON stays inside the adapter and the MCP
transport; none of it is what the model is given.
"""
import json


class Num:
    __slots__ = ("text",)

    def __init__(self, text):
        self.text = text

    def __eq__(self, other):
        return isinstance(other, Num) and other.text == self.text

    def __hash__(self):
        return hash(self.text)

    def __repr__(self):
        return f"Num({self.text!r})"

    def value(self):
        t = self.text
        if any(c in t for c in ".eE"):
            return float(t)
        return int(t)


def _pairs(items):
    out = {}
    for k, v in items:
        if k in out:
            raise ValueError(f"duplicate key {k!r}")
        out[k] = v
    return out


def loads(data):
    if isinstance(data, (bytes, bytearray)):
        data = data.decode("utf-8")
    return json.loads(
        data,
        parse_float=Num,
        parse_int=Num,
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"constant {c} is not JSON")),
        object_pairs_hook=_pairs,
    )


def plain(v):
    """The value with every Num turned into int or float."""
    if isinstance(v, Num):
        return v.value()
    if isinstance(v, dict):
        return {k: plain(x) for k, x in v.items()}
    if isinstance(v, list):
        return [plain(x) for x in v]
    return v


_ESC = {'"': '\\"', "\\": "\\\\", "\b": "\\b", "\f": "\\f", "\n": "\\n", "\r": "\\r", "\t": "\\t"}


def _string(s, out):
    out.append('"')
    for ch in s:
        e = _ESC.get(ch)
        if e is not None:
            out.append(e)
        elif ord(ch) < 0x20:
            out.append("\\u%04x" % ord(ch))
        else:
            out.append(ch)
    out.append('"')


def _dump(v, out):
    if v is None:
        out.append("null")
    elif v is True:
        out.append("true")
    elif v is False:
        out.append("false")
    elif isinstance(v, Num):
        out.append(v.text)
    elif isinstance(v, int):
        out.append(str(v))
    elif isinstance(v, float):
        if v != v or v in (float("inf"), float("-inf")):
            raise ValueError("a non-finite number is not JSON")
        out.append(json.dumps(v))
    elif isinstance(v, str):
        _string(v, out)
    elif isinstance(v, (list, tuple)):
        out.append("[")
        for i, x in enumerate(v):
            if i:
                out.append(",")
            _dump(x, out)
        out.append("]")
    elif isinstance(v, dict):
        out.append("{")
        for i, k in enumerate(sorted(v, key=lambda k: k.encode("utf-8"))):
            if not isinstance(k, str):
                raise ValueError(f"a key is not a string: {k!r}")
            if i:
                out.append(",")
            _string(k, out)
            out.append(":")
            _dump(v[k], out)
        out.append("}")
    else:
        raise ValueError(f"{type(v).__name__} is not JSON")


def dumps(v):
    """Canonical compact JSON, as UTF-8 bytes."""
    out = []
    _dump(v, out)
    return "".join(out).encode("utf-8")
