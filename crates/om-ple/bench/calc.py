#!/usr/bin/env python3
"""The workbook: every number computed here, none in a head (FLOW-1).

    calc.py BOOK.jsonl run LINES.json     add lines (a list, see below)
    calc.py BOOK.jsonl show [ID...]       lines with formula, inputs, state
    calc.py BOOK.jsonl open               what may not be used yet; exit 1 if any

A line of LINES.json is one of

    {"given":"q","value":"312.6","unit":"psf","source":"slab_schedule.csv line 2"}
    {"line":"P","formula":"(q + f) * s**2","unit":"lb","why":"load on one post"}
    {"recheck":"P","formula":"q*s*s + f*s*s"}

A formula names earlier lines. The only bare numbers it may hold are 0, 1, 2
and whole powers: any other number is a given with a source. Arithmetic is
exact (fractions), units are carried and must agree, and `unit` converts the
result. sqrt, exp, ln, log10, sin, cos and broken powers are worked to 50
digits; `pi` is a name. An angle is a given in deg or rad.
A line is `computed` until a recheck by another formula reaches the same value
(or within its `within`, a fraction, which needs a `because`); then it is
`recomputed` and may be used in what is handed in. A line never changes: a
correction is a new line under a new name.

To be replaced by the harness's fixed-point calculator (CALC-1) when built.
Runs in the task's container: Python 3 standard library only.
Provenance: written in this repository (packet FLOW-1, 2026-12-25).
"""

import ast
import decimal
import json
import math
import os
import sys
from fractions import Fraction as F

decimal.getcontext().prec = 50

# Exact by definition: foot, inch, pound, standard gravity (NIST SP 811, B.8);
# lb here is the pound-force, lbm the pound of mass.
_FT, _LBM, _G = F("0.3048"), F("0.45359237"), F("9.80665")
_LBF = _LBM * _G
_PI = F("3.14159265358979323846264338327950288419716939937510582097494")
_GAL = 231 * (_FT / 12) ** 3
UNITS = {
    "": (F(1), {}), "ratio": (F(1), {}), "pct": (F(1, 100), {}), "%": (F(1, 100), {}),
    "m": (F(1), {"m": 1}), "mm": (F(1, 1000), {"m": 1}), "cm": (F(1, 100), {"m": 1}), "km": (F(1000), {"m": 1}),
    "ft": (_FT, {"m": 1}), "in": (_FT / 12, {"m": 1}), "yd": (3 * _FT, {"m": 1}), "mi": (5280 * _FT, {"m": 1}),
    "sf": (_FT**2, {"m": 2}), "sy": (9 * _FT**2, {"m": 2}), "cf": (_FT**3, {"m": 3}), "cy": (27 * _FT**3, {"m": 3}),
    "gal": (_GAL, {"m": 3}), "L": (F(1, 1000), {"m": 3}),
    "s": (F(1), {"s": 1}), "min": (F(60), {"s": 1}), "hr": (F(3600), {"s": 1}), "day": (F(86400), {"s": 1}),
    "gpm": (_GAL / 60, {"m": 3, "s": -1}), "cfm": (_FT**3 / 60, {"m": 3, "s": -1}),
    "cfs": (_FT**3, {"m": 3, "s": -1}), "fps": (_FT, {"m": 1, "s": -1}),
    "kg": (F(1), {"kg": 1}), "lbm": (_LBM, {"kg": 1}),
    "rad": (F(1), {}), "deg": (_PI / 180, {}),
}


def _derived(name, scale, **dims):
    UNITS[name] = (F(scale), dims)


_derived("N", 1, kg=1, m=1, s=-2)
_derived("kN", 1000, kg=1, m=1, s=-2)
_derived("lb", _LBF, kg=1, m=1, s=-2)
_derived("lbf", _LBF, kg=1, m=1, s=-2)
_derived("kip", 1000 * _LBF, kg=1, m=1, s=-2)
_derived("Pa", 1, kg=1, m=-1, s=-2)
_derived("kPa", 1000, kg=1, m=-1, s=-2)
_derived("MPa", 10**6, kg=1, m=-1, s=-2)
_derived("psf", _LBF / _FT**2, kg=1, m=-1, s=-2)
_derived("psi", _LBF / (_FT / 12) ** 2, kg=1, m=-1, s=-2)
_derived("ksi", 1000 * _LBF / (_FT / 12) ** 2, kg=1, m=-1, s=-2)
_derived("pcf", _LBF / _FT**3, kg=1, m=-2, s=-2)
for _n, _k in (("W", 1), ("kW", 1000), ("MW", 10**6), ("VA", 1), ("kVA", 1000), ("MVA", 10**6)):
    _derived(_n, _k, kg=1, m=2, s=-3)
_derived("J", 1, kg=1, m=2, s=-2)
_derived("kWh", 3600000, kg=1, m=2, s=-2)
_derived("A", 1, A=1)
_derived("kA", 1000, A=1)
for _n, _k in (("V", 1), ("kV", 1000)):
    _derived(_n, _k, kg=1, m=2, s=-3, A=-1)
_derived("ohm", 1, kg=1, m=2, s=-3, A=-2)


class Refused(Exception):
    pass


def parse_unit(text):
    """`lb/ft`, `kip*ft`, `psf`, `units/day`. A name not in the table is a unit
    of its own kind, so it never cancels against anything else."""
    scale, dims, sign = F(1), {}, 1
    token = ""
    for ch in (text or "").replace(" ", "") + "\0":
        if ch not in "*/\0":
            token += ch
            continue
        name, _, power = token.partition("^")
        if not name and text:
            raise Refused(f"the unit {text!r} cannot be read")
        try:
            power = int(power or 1)
        except ValueError:
            raise Refused(f"the unit {text!r} cannot be read") from None
        k, d = UNITS.get(name, (F(1), {f"[{name}]": 1}))
        scale *= k ** (sign * power)
        for u, p in d.items():
            dims[u] = dims.get(u, 0) + sign * power * p
        sign, token = (-1 if ch == "/" else 1), ""
    return scale, {u: p for u, p in dims.items() if p}


class Quantity:
    def __init__(self, si, dims, exact=True):
        self.si, self.dims, self.exact = F(si), {u: p for u, p in dims.items() if p}, exact

    def like(self, other, what):
        if self.dims != other.dims:
            raise Refused(f"units do not agree in {what}: {self.dims or 'none'} and {other.dims or 'none'}")

    def times(self, other, sign):
        dims = dict(self.dims)
        for u, p in other.dims.items():
            dims[u] = dims.get(u, 0) + sign * p
        if sign < 0 and other.si == 0:
            raise Refused("division by zero")
        si = self.si * other.si if sign > 0 else self.si / other.si
        return Quantity(si, dims, self.exact and other.exact)


def _dec(x):
    return decimal.Decimal(x.numerator) / decimal.Decimal(x.denominator)


def _power(a, b):
    if b.dims:
        raise Refused("a power has a unit")
    if b.si.denominator == 1:
        if a.si == 0 and b.si < 0:
            raise Refused("division by zero")
        return Quantity(a.si ** int(b.si), {u: p * int(b.si) for u, p in a.dims.items()}, a.exact and b.exact)
    if a.si < 0:
        raise Refused("a broken power of a negative number")
    si = F(_dec(a.si) ** _dec(b.si)) if a.si else F(0)
    return Quantity(si, {u: p * b.si for u, p in a.dims.items()}, False)


def _plain(name, q):
    if q.dims:
        raise Refused(f"{name} of a quantity with a unit: {q.dims}")
    return q


def _wave(x, odd):
    """Sine or cosine of x radians by its series, after taking off whole turns."""
    x = _dec(x % (2 * _PI))
    term, total, n = (x if odd else decimal.Decimal(1)), decimal.Decimal(0), 1 if odd else 0
    while total + term != total:
        total += term
        term *= -x * x / ((n + 1) * (n + 2))
        n += 2
    return F(total)


def _call(name, args):
    if name in ("min", "max") and len(args) > 1:
        for q in args[1:]:
            args[0].like(q, name)
        return (min if name == "min" else max)(args, key=lambda q: q.si)
    if len(args) != 1:
        raise Refused(f"{name} takes one value")
    q = args[0]
    if name == "abs":
        return Quantity(abs(q.si), q.dims, q.exact)
    if name in ("ceil", "floor"):
        return Quantity(getattr(math, name)(_plain(name, q).si), {}, q.exact)
    if name == "sqrt":
        return _power(q, Quantity(F(1, 2), {}))
    if name in ("exp", "ln", "log10"):
        x = _dec(_plain(name, q).si)
        if name != "exp" and x <= 0:
            raise Refused(f"{name} of a number that is not above zero")
        return Quantity(F(getattr(x, name)()), {}, False)
    if name in ("sin", "cos"):
        return Quantity(_wave(_plain(name, q).si, name == "sin"), {}, False)
    raise Refused(f"no function {name}")


def evaluate(formula, names):
    """The formula's value and the names it used."""
    used = []

    def go(n, power=False):
        if isinstance(n, ast.Name):
            if n.id == "pi" and "pi" not in names:
                return Quantity(_PI, {}, False)
            if n.id not in names:
                raise Refused(f"{n.id} is not a line of the workbook")
            used.append(n.id)
            return names[n.id]
        if isinstance(n, ast.Constant) and type(n.value) is int and (n.value in (0, 1, 2) or power):
            return Quantity(n.value, {})
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            raise Refused(f"the bare number {n.value} needs a source: enter it as a given")
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            q = go(n.operand, power)
            return Quantity(-q.si, q.dims, q.exact)
        if isinstance(n, ast.BinOp):
            a = go(n.left)
            b = go(n.right, isinstance(n.op, ast.Pow))
            if isinstance(n.op, (ast.Add, ast.Sub)):
                a.like(b, ast.unparse(n))
                return Quantity(a.si + b.si if isinstance(n.op, ast.Add) else a.si - b.si, a.dims, a.exact and b.exact)
            if isinstance(n.op, ast.Mult):
                return a.times(b, 1)
            if isinstance(n.op, ast.Div):
                return a.times(b, -1)
            if isinstance(n.op, ast.Pow):
                return _power(a, b)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords:
            return _call(n.func.id, [go(a) for a in n.args])
        raise Refused(f"not arithmetic: {ast.unparse(n)}")

    try:
        tree = ast.parse(formula, mode="eval")
    except SyntaxError as e:
        raise Refused(f"the formula cannot be read: {e.msg}") from None
    return go(tree.body), sorted(set(used))


def written(x, digits=12):
    """Shortest decimal that is exact, else `digits` significant figures."""
    d = x.denominator
    while d % 2 == 0:
        d //= 2
    while d % 5 == 0:
        d //= 5
    if d == 1:
        text = format(_dec(x), "f")
        if len(text) < 40:
            return text.rstrip("0").rstrip(".") if "." in text else text
    with decimal.localcontext() as c:
        c.prec = digits
        return format(+_dec(x), "f")


class Book:
    def __init__(self, path=None):
        self.path, self.lines, self.values = path, {}, {}
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for n, text in enumerate(f, 1):
                    entry = json.loads(text)
                    kept = {k: entry.pop(k, None) for k in ("shows", "uses")}
                    if self._take(entry) != kept:
                        raise Refused(f"{path} line {n} does not work out again: it was changed by hand")

    def _take(self, e):
        kind = next((k for k in ("given", "line", "recheck") if k in e), None)
        name = e.get(kind) if kind else None
        if not isinstance(name, str) or not name.isidentifier():
            raise Refused(f"no given, line or recheck with a name in {e}")
        if kind == "recheck":
            if name not in self.lines or "formula" not in self.lines[name]:
                raise Refused(f"there is no computed line {name} to recheck")
            first = self.lines[name]
            if ast.dump(ast.parse(first["formula"])) == ast.dump(ast.parse(e["formula"])):
                raise Refused(f"the recheck of {name} is the same formula again")
            q, used = evaluate(e["formula"], self.values)
            if name in used:
                raise Refused(f"the recheck of {name} uses {name}")
            q.like(self.values[name], f"the recheck of {name}")
            within = F(str(e.get("within", 0)))
            if within and not e.get("because"):
                raise Refused("`within` needs a `because`")
            both_exact = q.exact and self.values[name].exact
            slack = max(within, F(0) if both_exact else F(1, 10**30)) * abs(self.values[name].si)
            if abs(q.si - self.values[name].si) > slack:
                k = parse_unit(first.get("unit"))[0]
                raise Refused(f"{name} is {written(self.values[name].si / k)} and its recheck {written(q.si / k)} {first.get('unit', '')}")
            first["state"] = "recomputed"
            return {"shows": "agrees", "uses": used}
        if name in self.lines:
            raise Refused(f"{name} is already in the workbook; a correction is a new line")
        scale, dims = parse_unit(e.get("unit"))
        if kind == "given":
            if not str(e.get("source", "")).strip():
                raise Refused(f"the given {name} has no source")
            try:
                value = F(str(e["value"]).replace(",", ""))
            except (KeyError, ValueError, ZeroDivisionError):
                raise Refused(f"the given {name} has no value that is a number") from None
            self.values[name] = Quantity(value * scale, dims)
            self.lines[name] = {**e, "state": "given"}
            return {"shows": written(value), "uses": []}
        q, used = evaluate(e["formula"], self.values)
        q.like(Quantity(1, dims), f"{name}, which is to be in {e.get('unit') or 'no unit'}")
        self.values[name] = q
        self.lines[name] = {**e, "state": "computed", "uses": used}
        return {"shows": written(q.si / scale), "uses": used}

    def add(self, entry):
        kept = self._take(dict(entry))
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({**entry, **kept}, ensure_ascii=False) + "\n")
        return kept["shows"]

    def value(self, name, unit=None):
        """A line's exact value in `unit` (its own unit when none is named)."""
        line = self.lines[name]
        scale, dims = parse_unit(line.get("unit") if unit is None else unit)
        self.values[name].like(Quantity(1, dims), name)
        return self.values[name].si / scale

    def open(self):
        """Lines that are not yet recomputed, or rest on one that is not."""
        bad = {}
        for name, line in self.lines.items():
            if line["state"] == "computed":
                bad[name] = "no second route"
            else:
                rests = [u for u in line.get("uses", []) if u in bad]
                if rests:
                    bad[name] = f"rests on {', '.join(rests)}"
        return bad


def main(argv):
    if len(argv) < 2 or argv[1] not in ("run", "show", "open"):
        print(__doc__, file=sys.stderr)
        return 2
    try:
        book = Book(argv[0])
        if argv[1] == "run":
            with open(argv[2], encoding="utf-8") as f:
                entries = json.load(f, parse_float=str)
            for e in entries:
                shows = book.add(e)
                name = e.get("given") or e.get("line") or e.get("recheck")
                print(f"{name} = {shows} {e.get('unit', '')}".rstrip())
        elif argv[1] == "show":
            for name in argv[2:] or book.lines:
                x = book.lines[name]
                print(f"{name} = {written(book.value(name))} {x.get('unit', '')} [{x['state']}] "
                      f"{x.get('formula') or x.get('source')}" + (f"  ({x['why']})" if x.get("why") else ""))
        else:
            bad = book.open()
            for name, why in bad.items():
                print(f"{name}: {why}")
            print(f"{len(book.lines)} lines, {len(bad)} may not be used yet")
            return 1 if bad else 0
    except (Refused, KeyError, OSError, ValueError, SyntaxError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
