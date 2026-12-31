"""Values with units, and formulas over named values. Standard library only.
Provenance: written here for the om-ple scenario bench, 2026-12-31.
"""
import ast
import math
import re

# length, mass, time, temperature, current
_L, _M, _T, _K, _A = (1, 0, 0, 0, 0), (0, 1, 0, 0, 0), (0, 0, 1, 0, 0), (0, 0, 0, 1, 0), (0, 0, 0, 0, 1)
NONE = (0, 0, 0, 0, 0)
FORCE, STRESS = (1, 1, -2, 0, 0), (-1, 1, -2, 0, 0)
ENERGY, POWER = (2, 1, -2, 0, 0), (2, 1, -3, 0, 0)
LBF = 4.4482216152605
UNITS = {"1": (1, NONE), "m": (1, _L), "mm": (1e-3, _L), "cm": (1e-2, _L), "km": (1e3, _L), "in": (0.0254, _L), "ft": (0.3048, _L),
         "kg": (1, _M), "g": (1e-3, _M), "t": (1e3, _M), "lbm": (0.45359237, _M), "s": (1, _T), "min": (60, _T), "h": (3600, _T),
         "K": (1, _K), "dC": (1, _K), "dF": (5 / 9, _K), "N": (1, FORCE), "kN": (1e3, FORCE), "MN": (1e6, FORCE), "lbf": (LBF, FORCE),
         "kip": (1e3 * LBF, FORCE), "Pa": (1, STRESS), "kPa": (1e3, STRESS), "MPa": (1e6, STRESS), "GPa": (1e9, STRESS), "bar": (1e5, STRESS),
         "psi": (LBF / 0.0254**2, STRESS), "ksi": (1e3 * LBF / 0.0254**2, STRESS), "psf": (LBF / 0.3048**2, STRESS),
         "ksf": (1e3 * LBF / 0.3048**2, STRESS), "plf": (LBF / 0.3048, (0, 1, -2, 0, 0)), "klf": (1e3 * LBF / 0.3048, (0, 1, -2, 0, 0)),
         "pcf": (LBF / 0.3048**3, (-2, 1, -2, 0, 0)), "L": (1e-3, (3, 0, 0, 0, 0)), "gal": (3.785411784e-3, (3, 0, 0, 0, 0)),
         "gpm": (3.785411784e-3 / 60, (3, 0, -1, 0, 0)), "cfs": (0.3048**3, (3, 0, -1, 0, 0)), "mph": (0.44704, (1, 0, -1, 0, 0)),
         "acre": (4046.8564224, (2, 0, 0, 0, 0)), "%": (0.01, NONE),
         "J": (1, ENERGY), "kJ": (1e3, ENERGY), "MJ": (1e6, ENERGY), "kWh": (3.6e6, ENERGY), "W": (1, POWER), "kW": (1e3, POWER), "MW": (1e6, POWER),
         "VA": (1, POWER), "kVA": (1e3, POWER), "MVA": (1e6, POWER), "hp": (745.6998715822702, POWER), "Btu": (1055.05585262, ENERGY),
         "tonR": (12000 * 1055.05585262 / 3600, POWER), "A": (1, _A), "kA": (1e3, _A), "V": (1, (2, 1, -3, 0, -1)), "kV": (1e3, (2, 1, -3, 0, -1)),
         "ohm": (1, (2, 1, -3, 0, -2)), "mohm": (1e-3, (2, 1, -3, 0, -2))}
# A thermometer's reading, which has a zero of its own: turned into kelvin once, where it is given.
READING = {"degC": (1.0, 273.15), "degF": (5 / 9, 459.67)}
# Multipliers that are arithmetic. Any other bare number needs a source.
PLAIN = {0, 1, 2, 3, 4, 0.5}


class Refused(ValueError):
    """The case cannot be read as it stands."""


def unit(text):
    """Factor to SI and dimensions of a unit such as kN*m, lbf/ft^2 or in^4."""
    if text in READING:
        return READING[text][0], _K
    factor, dims, sign = 1.0, NONE, 1
    parts = re.split(r"([*/])", str(text).replace(" ", ""))
    for part in parts:
        if part == "*" or part == "/":
            sign = 1 if part == "*" else -1
            continue
        m = re.fullmatch(r"([A-Za-z%1]+)(?:\^(-?\d+))?", part)
        if not m or m[1] not in UNITS:
            raise Refused(f"unit {text!r}")
        power = sign * int(m[2] or 1)
        f, d = UNITS[m[1]]
        factor *= f**power
        dims = tuple(a + b * power for a, b in zip(dims, d))
        sign = 1
    return factor, dims


class Q:
    """A value in SI with its dimensions. An exact zero has any dimension."""
    __slots__ = ("v", "d")

    def __init__(self, v, d=NONE):
        self.v, self.d = float(v), d
        if not math.isfinite(self.v):
            raise Refused("a value is not finite")

    def like(self, other):
        if self.d != other.d and self.v != 0 and other.v != 0:
            raise Refused(f"units do not match: {self.d} and {other.d} (length, mass, time, temperature, current)")
        return other.d if self.v == 0 else self.d

    def __add__(self, o):
        return Q(self.v + o.v, self.like(o))

    def __sub__(self, o):
        return Q(self.v - o.v, self.like(o))

    def __mul__(self, o):
        return Q(self.v * o.v, tuple(a + b for a, b in zip(self.d, o.d)))

    def __truediv__(self, o):
        if o.v == 0:
            raise Refused("division by zero")
        return Q(self.v / o.v, tuple(a - b for a, b in zip(self.d, o.d)))

    def __neg__(self):
        return Q(-self.v, self.d)


OPS = {ast.Add: Q.__add__, ast.Sub: Q.__sub__, ast.Mult: Q.__mul__, ast.Div: Q.__truediv__}


def work(text, names, bare):
    """Value of a formula over names. A number with no source goes into `bare`."""
    if isinstance(text, bool) or not isinstance(text, (str, int, float)):
        raise Refused(f"{text!r} is not a formula")
    text = str(text)
    if len(text) > 500:
        raise Refused("a formula is over 500 characters")
    try:
        tree = ast.parse(text, mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        raise Refused(f"formula {text[:80]!r}") from None

    def go(n):
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](go(n.left), go(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -go(n.operand)
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            if n.value not in PLAIN:
                bare.add(f"{n.value} in {text[:80]}")
            return Q(n.value)
        if isinstance(n, ast.Name):
            if n.id not in names:
                raise Refused(f"{n.id} is not among the givens")
            return names[n.id]
        raise Refused(f"formula {text[:80]!r}")
    return go(tree)


def need(q, text, what):
    """The SI number of `q`, once it has the dimensions of the unit `text`."""
    d = unit(text)[1]
    if q.v != 0 and q.d != d:
        raise Refused(f"{what} is not in units like {text}")
    return q.v
