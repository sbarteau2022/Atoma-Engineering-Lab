"""IFC reader: a building model's elements, one line each, with the storey,
place, section, extrusion, material, properties and quantities it carries.

Provenance: written in this repository (PLE readers, 2026-12-28). No source
file is carried and no library is used: an IFC file is ISO 10303-21 clear
text, and the positions of the attributes read here are those of the IFC2X3,
IFC4 and IFC4X3 schemas.

Values stand as the file writes them. Only places are computed: the placements
an element hangs from are multiplied out, in the file's own length unit.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from .facts import Malformed, Reading, Unread, revision_hints

_STRING = r"'(?:[^']|'')*'"
_COMMENT = re.compile(rf"({_STRING})|/\*.*?\*/", re.S)
_ENTITY = re.compile(rf"#(\d+)\s*=\s*([A-Za-z0-9_]+)\s*\(((?:[^';]|{_STRING})*)\)\s*;")
_STATEMENT = re.compile(r"#\d+\s*=")
_TOKEN = re.compile(rf"\s*({_STRING}|[(),]|[^\s(),']+)")
_ENCODED = re.compile(r"\\X2\\([0-9A-Fa-f]*)\\X0\\|\\X4\\([0-9A-Fa-f]*)\\X0\\|\\X\\([0-9A-Fa-f]{2})|\\S\\(.)|\\P[A-I]\\|\\\\", re.S)

# What has a GlobalId but is no element: relations, definitions, the project.
_NO_ELEMENT = re.compile(r"IFC(REL|PROPERTY|PROJECT|ELEMENTQUANTITY)|.*(TYPE|STYLE|TEMPLATE)$|IFC(WINDOW|DOOR)(LINING|PANEL)PROPERTIES")
_SPATIAL = ("IFCSITE", "IFCBUILDING", "IFCBUILDINGSTOREY", "IFCSPACE", "IFCFACILITY", "IFCFACILITYPART", "IFCBRIDGE",
            "IFCBRIDGEPART", "IFCROAD", "IFCROADPART", "IFCRAILWAY", "IFCRAILWAYPART")
# More points of an outline than this are counted, not listed.
MAX_POINTS = 24


def decode(text: str) -> str:
    """The text of a STEP string without its outer quotes."""
    def one(m: re.Match) -> str:
        if m.group(1) is not None:
            return bytes.fromhex(m.group(1)).decode("utf-16-be", "replace")
        if m.group(2) is not None:
            return bytes.fromhex(m.group(2)).decode("utf-32-be", "replace")
        if m.group(3) is not None:
            return chr(int(m.group(3), 16))
        if m.group(4) is not None:
            return chr(ord(m.group(4)) + 128)
        return "\\" if m.group(0) == "\\\\" else ""
    return _ENCODED.sub(one, text.replace("''", "'"))


class Text(str):
    """A string of the file, apart from references, numbers and enumerations."""


class Typed(tuple):
    """`IFCLABEL('x')`: the type's name and the value."""


def arguments(raw: str) -> list:
    """The arguments of one entity: Text, str as written, None for `$` and `*`,
    list, or Typed."""
    stack, name = [[]], None
    names = []
    for m in _TOKEN.finditer(raw):
        t = m.group(1)
        if t == "(":
            names.append(name)
            name = None
            stack.append([])
        elif t == ")":
            if name is not None:
                stack[-1].append(name)
                name = None
            done, opened = stack.pop(), names.pop()
            stack[-1].append(done if opened is None else Typed((opened, done[0] if done else None)))
        elif t == ",":
            if name is not None:
                stack[-1].append(name)
                name = None
        elif t in ("$", "*"):
            stack[-1].append(None)
        elif t[0] == "'":
            stack[-1].append(Text(decode(t[1:-1])))
        else:
            name = t
    if name is not None:
        stack[-1].append(name)
    return stack[0]


class Model:
    def __init__(self, text: str):
        self.raw = {int(m.group(1)): (m.group(2).upper(), m.group(3)) for m in _ENTITY.finditer(text)}
        self.of_type = defaultdict(list)
        for number, (kind, _) in self.raw.items():
            self.of_type[kind].append(number)
        self.args = lru_cache(maxsize=None)(lambda number: arguments(self.raw[number][1]))
        self.frame = lru_cache(maxsize=None)(self._frame)

    def kind(self, ref) -> str:
        return self.raw[ref][0] if ref in self.raw else ""

    def get(self, ref: int | None, at: int):
        """One argument; a reference comes as its number, a list of them as numbers."""
        if isinstance(ref, list):
            raise Malformed("a list stands where the schema asks for one reference")
        if ref not in self.raw:
            return None
        args = self.args(ref)
        return link(args[at]) if at < len(args) else None

    def one(self, ref: int | None, at: int):
        """An argument the schema gives one reference."""
        value = self.get(ref, at)
        if isinstance(value, list):
            raise Malformed(f"#{ref} {self.kind(ref)}: attribute {at + 1} must be one reference, and a list stands there")
        return value

    def many(self, ref: int | None, at: int) -> list:
        """An argument the schema gives a list of references."""
        value = self.get(ref, at)
        if value is not None and not isinstance(value, list):
            stands = f"#{value}" if isinstance(value, int) else value
            raise Malformed(f"#{ref} {self.kind(ref)}: attribute {at + 1} must be a list in brackets, and {stands} stands there")
        return value or []

    def numbers(self, ref: int | None) -> list[float]:
        """The coordinates of a point or the ratios of a direction."""
        return [float(v) for v in (self.get(ref, 0) or [])]

    def axes(self, ref: int | None):
        """The 4x4 frame of an IfcAxis2Placement3D or 2D."""
        if ref not in self.raw:
            return IDENTITY
        flat = self.kind(ref) == "IFCAXIS2PLACEMENT2D"
        origin = (self.numbers(self.get(ref, 0)) + [0.0] * 3)[:3]
        z = None if flat else self.numbers(self.get(ref, 1))
        x = self.numbers(self.get(ref, 1 if flat else 2))
        z = unit(z or [0.0, 0.0, 1.0])
        x = (x + [0.0] * 3)[:3] if x else ([1.0, 0.0, 0.0] if abs(z[0]) < 1 - 1e-9 else [0.0, 0.0, 1.0])
        along = sum(a * b for a, b in zip(x, z))
        x = unit([a - along * b for a, b in zip(x, z)])
        y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]]
        return (x, y, z, origin)

    def _frame(self, ref: int | None):
        """The frame of an object placement in the model's own coordinates;
        None when it is of a kind not read here (grid, linear)."""
        chain, seen = [], set()
        while ref in self.raw:
            if self.kind(ref) != "IFCLOCALPLACEMENT" or ref in seen:
                return None
            seen.add(ref)
            chain.append(self.axes(self.get(ref, 1)))
            ref = self.get(ref, 0)
        out = IDENTITY
        for frame in reversed(chain):
            out = within(out, frame)
        return out


IDENTITY = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0])


def link(value):
    if isinstance(value, list):
        return [link(v) for v in value]
    if isinstance(value, str) and not isinstance(value, Text) and value.startswith("#") and value[1:].isdigit():
        return int(value[1:])
    return value


def unit(v: list[float]) -> list[float]:
    size = math.sqrt(sum(a * a for a in v))
    return [a / size for a in v] if size else [0.0, 0.0, 1.0]


def turn(frame, v) -> list[float]:
    return [sum(frame[k][i] * v[k] for k in range(3)) for i in range(3)]


def move(frame, p) -> list[float]:
    return [a + b for a, b in zip(turn(frame, p), frame[3])]


def within(outer, inner):
    return (turn(outer, inner[0]), turn(outer, inner[1]), turn(outer, inner[2]), move(outer, inner[3]))


def shown(p) -> str:
    # To a millionth of the file's unit, so 0.30000000000000004 is 0.3.
    return "(" + ", ".join(f"{round(v, 6) + 0.0:.6f}".rstrip("0").rstrip(".") for v in p) + ")"


def plain(value) -> str:
    """A value as the file writes it."""
    if value is None:
        return "not given"
    if isinstance(value, Typed):
        return plain(value[1])
    if isinstance(value, Text):
        return value if value else '""'
    if isinstance(value, list):
        return ", ".join(plain(v) for v in value)
    if isinstance(value, int):
        return f"#{value}"
    return value.strip(".") if value.startswith(".") else value


def named(value) -> str:
    return " ".join(value.split()) if isinstance(value, Text) else ""


def unit_name(m: Model, ref) -> str:
    kind = m.kind(ref)
    if kind == "IFCSIUNIT":
        return " ".join(plain(v) for v in m.args(ref)[2:4] if v is not None)
    if kind in ("IFCCONVERSIONBASEDUNIT", "IFCCONVERSIONBASEDUNITWITHOFFSET", "IFCCONTEXTDEPENDENTUNIT"):
        return named(m.get(ref, 2))
    if kind == "IFCMONETARYUNIT":
        return plain(m.get(ref, 0))
    if kind == "IFCDERIVEDUNIT":
        parts = [(unit_name(m, m.get(e, 0)), plain(m.get(e, 1))) for e in m.get(ref, 0) or []]
        return " ".join(f"{name}^{power}" for name, power in parts)
    return ""


def properties(m: Model, ref: int) -> list[str]:
    """`Set.Name=value` for each property or quantity of a set."""
    kind, out = m.kind(ref), []
    set_name = named(m.get(ref, 2)) or f"#{ref}"

    def say(owner: str, item: int) -> None:
        k, name = m.kind(item), named(m.get(item, 0))
        if k == "IFCPROPERTYSINGLEVALUE":
            value, unit_of = plain(m.get(item, 2)), m.get(item, 3)
        elif k == "IFCPROPERTYENUMERATEDVALUE":
            value, unit_of = plain(m.get(item, 2)), None
        elif k == "IFCPROPERTYLISTVALUE":
            value, unit_of = plain(m.get(item, 2)), m.get(item, 3)
        elif k == "IFCPROPERTYBOUNDEDVALUE":
            upper, lower = m.get(item, 2), m.get(item, 3)
            value, unit_of = f"{plain(lower)} to {plain(upper)}", m.get(item, 4)
        elif k == "IFCPROPERTYTABLEVALUE":
            value = f"[{plain(m.get(item, 2))}] gives [{plain(m.get(item, 3))}]"
            unit_of = None
        elif k in ("IFCCOMPLEXPROPERTY", "IFCPHYSICALCOMPLEXQUANTITY"):
            for part in m.get(item, 3 if k == "IFCCOMPLEXPROPERTY" else 2) or []:
                say(f"{owner}.{name}", part)
            return
        elif k.startswith("IFCQUANTITY"):
            value, unit_of = plain(m.get(item, 3)), m.get(item, 2)
        else:
            value, unit_of = f"#{item} {k}", None
        out.append(f"{owner}.{name}={value}" + (f" {unit_name(m, unit_of)}" if unit_of else ""))

    if kind == "IFCPROPERTYSET":
        for item in m.get(ref, 4) or []:
            say(set_name, item)
    elif kind == "IFCELEMENTQUANTITY":
        for item in m.get(ref, 5) or []:
            say(set_name, item)
    elif kind:
        # A set with fixed attributes (IfcDoorLiningProperties and its like).
        out += [f"{set_name}.{kind}[{i}]={plain(v)}" for i, v in enumerate(m.args(ref)[4:], 4) if v is not None]
    return out


def material(m: Model, ref) -> str:
    """A material, or the layers, profiles or parts of one, with their sizes."""
    kind = m.kind(ref)
    if kind == "IFCMATERIAL":
        return named(m.get(ref, 0))
    if kind in ("IFCMATERIALLAYERSETUSAGE", "IFCMATERIALPROFILESETUSAGE", "IFCMATERIALPROFILESETUSAGETAPERING"):
        return material(m, m.get(ref, 0))
    if kind == "IFCMATERIALLIST":
        return "; ".join(material(m, x) for x in m.get(ref, 0) or [])
    if kind == "IFCMATERIALLAYERSET":
        return "; ".join(material(m, x) for x in m.get(ref, 0) or [])
    if kind in ("IFCMATERIALPROFILESET", "IFCMATERIALCONSTITUENTSET"):
        return "; ".join(material(m, x) for x in m.get(ref, 2) or [])
    if kind in ("IFCMATERIALLAYER", "IFCMATERIALLAYERWITHOFFSETS"):
        return f"{material(m, m.get(ref, 0))} {plain(m.get(ref, 1))}".strip()
    if kind in ("IFCMATERIALPROFILE", "IFCMATERIALPROFILEWITHOFFSETS"):
        return f"{material(m, m.get(ref, 2))} {profile(m, m.get(ref, 3))}".strip()
    if kind == "IFCMATERIALCONSTITUENT":
        return f"{named(m.get(ref, 0))} {material(m, m.get(ref, 2))}".strip()
    return f"#{ref} {kind}" if kind else ""


def profile(m: Model, ref) -> str:
    """A section: its kind, name and sizes in the schema's order, or its outline."""
    kind, name = m.kind(ref), named(m.get(ref, 1))
    if not kind:
        return ""
    if kind in ("IFCARBITRARYCLOSEDPROFILEDEF", "IFCARBITRARYPROFILEDEFWITHVOIDS"):
        curve = m.get(ref, 2)
        points = m.get(curve, 0) if m.kind(curve) == "IFCPOLYLINE" else None
        if points and len(points) <= MAX_POINTS:
            outline = " ".join(shown(m.numbers(p)) for p in points)
        else:
            outline = f"of {len(points)} points, see #{curve}" if points else f"see #{curve} {m.kind(curve)}"
        voids = len(m.get(ref, 3) or []) if kind.endswith("VOIDS") else 0
        return " ".join(x for x in (name, "outline", outline, f"with {voids} voids" if voids else "") if x)
    if kind == "IFCDERIVEDPROFILEDEF":
        return f"{name} from {profile(m, m.get(ref, 2))}".strip()
    if kind == "IFCCOMPOSITEPROFILEDEF":
        return f"{name} of " + "; ".join(profile(m, p) for p in m.get(ref, 2) or [])
    return " ".join([kind, *([name] if name else []), *(plain(v) for v in m.args(ref)[3:] if v is not None)])


def shapes(m: Model, ref, frame) -> list[str]:
    """The solids of a product's shape, extrusions with their two ends."""
    out: list[str] = []
    other: Counter = Counter()

    def item(number, frame, depth: int) -> None:
        kind = m.kind(number)
        if kind == "IFCEXTRUDEDAREASOLID":
            section, axes, way, length = (m.get(number, i) for i in range(4))
            along = float(length)
            text = f"extruded {shown([along])[1:-1]}"
            if frame is not None:
                at = within(frame, m.axes(axes))
                end = move(at, [along * v for v in unit(m.numbers(way))])
                text += f" from {shown(at[3])} to {shown(end)}"
            out.append(f"{text}, profile {profile(m, section)}")
        elif kind == "IFCMAPPEDITEM" and depth < 8:
            source, target = m.get(number, 0), m.get(number, 1)
            inner = operator(m, target)
            if frame is not None and inner is not None:
                frame = within(within(frame, inner), inverse(m.axes(m.get(source, 0))))
            else:
                frame = None
            for part in m.get(m.get(source, 1), 3) or []:
                item(part, frame, depth + 1)
        elif kind in ("IFCBOOLEANCLIPPINGRESULT", "IFCBOOLEANRESULT") and depth < 8:
            item(m.get(number, 1), frame, depth + 1)
            out.append(f"cut by #{m.get(number, 2)} {m.kind(m.get(number, 2))}")
        elif kind:
            other[kind] += 1

    for shape in m.get(ref, 2) or []:
        # The axis, footprint and box of an element repeat its body.
        if named(m.get(shape, 1)) in ("Axis", "FootPrint", "Box", "Annotation", "Clearance"):
            continue
        for number in m.get(shape, 3) or []:
            item(number, frame, 0)
    return out + [f"{n} {kind}" for kind, n in other.items()]


def operator(m: Model, ref):
    """The frame of an IfcCartesianTransformationOperator3D; None when it scales."""
    if ref not in m.raw or not m.kind(ref).startswith("IFCCARTESIANTRANSFORMATIONOPERATOR3D"):
        return None
    if any(s is not None and float(s) != 1.0 for s in [m.get(ref, 3), *m.args(ref)[5:]]):
        return None
    origin = m.numbers(m.get(ref, 2))
    x, y, z = (m.numbers(m.get(ref, i)) for i in (0, 1, 4))
    z = unit(z or [0.0, 0.0, 1.0])
    x = x or ([1.0, 0.0, 0.0] if abs(z[0]) < 1 - 1e-9 else [0.0, 1.0, 0.0])
    along = sum(a * b for a, b in zip(x, z))
    x = unit([a - along * b for a, b in zip(x, z)])
    right = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]]
    if y and sum(a * b for a, b in zip(y, right)) < 0:
        right = [-v for v in right]  # a mirrored copy
    return (x, right, z, origin)


def inverse(frame):
    x, y, z, origin = frame
    columns = ([x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]])
    return (*columns, [-v for v in turn((*columns, None), origin)])


def is_id(value) -> bool:
    return isinstance(value, Text) and len(value) == 22


def read(path: Path, reading: Reading, render_dir: Path | None) -> None:
    text = path.read_bytes().decode("utf-8", "replace")
    if "ISO-10303-21" not in text[:4096]:
        reading.fail("not a STEP file: no ISO-10303-21 at its start")
        return
    if "/*" in text:
        text = _COMMENT.sub(lambda m: m.group(1) or " ", text)
    header, _, data = text.partition("DATA;")
    m = Model(data)
    say = lambda place, line: reading.lines.append({"place": place, "text": line})  # noqa: E731

    schema = re.search(r"FILE_SCHEMA\s*\(\s*\(\s*'([^']*)'", header)
    file_name = re.search(rf"FILE_NAME\s*\(\s*({_STRING})\s*,\s*({_STRING})", header)
    first = f"schema {schema.group(1) if schema else 'not given'}"
    if file_name:
        first += f", file name {decode(file_name.group(1)[1:-1])}, written {decode(file_name.group(2)[1:-1])}"
    say({"header": "file"}, first)
    revision_hints(reading, path.name, "file name")
    revision_hints(reading, header, "header")
    if (found := len(_STATEMENT.findall(data))) > len(m.raw):
        reading.unread.append(Unread({"entities": found - len(m.raw)}, "statements that are not simple entities"))

    for project in m.of_type["IFCPROJECT"]:
        units = []
        for u in m.many(m.one(project, 8), 0):
            at = {"IFCMONETARYUNIT": None}.get(m.kind(u), 1)
            units.append(f"{plain(m.get(u, at)) if at else 'MONEY'} {unit_name(m, u)}")
        say({"id": f"#{project}", "header": "units"}, ", ".join(units) or "no units given")
        revision_hints(reading, " ".join(named(m.get(project, i)) for i in (2, 3, 5, 6)), "project")

    # Which element stands in, belongs to, fills and is defined by which.
    inside, sets, types, materials, voids, fills = {}, defaultdict(list), {}, defaultdict(list), {}, {}
    groups = defaultdict(list)

    def each(kind: str, many: int, one: int):
        for rel in m.of_type[kind]:
            single = m.get(rel, one)
            for x in m.many(rel, many):
                yield x, single

    for x, one in each("IFCRELCONTAINEDINSPATIALSTRUCTURE", 4, 5):
        inside[x] = one
    for kind in ("IFCRELAGGREGATES", "IFCRELNESTS"):
        for x, one in each(kind, 5, 4):
            inside.setdefault(x, one)
    for x, one in each("IFCRELDEFINESBYPROPERTIES", 4, 5):
        sets[x] += one if isinstance(one, list) else [one]
    for x, one in each("IFCRELDEFINESBYTYPE", 4, 5):
        types[x] = one
    for x, one in each("IFCRELASSOCIATESMATERIAL", 4, 5):
        materials[x].append(one)
    for x, one in each("IFCRELASSIGNSTOGROUP", 4, 6):
        groups[x].append(one)
    for rel in m.of_type["IFCRELVOIDSELEMENT"]:
        voids[m.get(rel, 5)] = m.get(rel, 4)
    for rel in m.of_type["IFCRELFILLSELEMENT"]:
        fills[m.get(rel, 5)] = m.get(rel, 4)

    first_text = re.compile(r"\s*'")
    objects = [n for n, (kind, raw) in m.raw.items()
               if first_text.match(raw) and not _NO_ELEMENT.match(kind) and is_id(m.get(n, 0))]
    counts = Counter(m.kind(n) for n in objects if m.kind(n) not in _SPATIAL)
    say({"header": "elements"}, ", ".join(f"{n} {kind}" for kind, n in counts.most_common()) or "no elements")

    def one_name(ref) -> str:
        return f'"{named(m.get(ref, 2))}"' if named(m.get(ref, 2)) else f"#{ref}"

    type_lines = lru_cache(maxsize=None)(
        lambda ref: [p for s in m.get(ref, 5) or [] for p in properties(m, s)])
    set_lines = lru_cache(maxsize=None)(lambda ref: properties(m, ref))
    failed = Counter()
    for number in sorted(objects, key=lambda n: m.kind(n) not in _SPATIAL):
        kind, args = m.kind(number), m.args(number)
        place = {"id": f"#{number}", "entity": kind}
        try:
            parts = [f'name="{named(m.get(number, 2))}"', f"guid={args[0]}"]
            if kind in _SPATIAL:
                parts[0] = f'{kind} "{named(m.get(number, 2))}"'
                if named(m.get(number, 7)):
                    parts.append(f'long name "{named(m.get(number, 7))}"')
                if kind == "IFCBUILDINGSTOREY":
                    parts.append(f"elevation {plain(m.get(number, 9))}")
            elif named(m.get(number, 7)):
                parts.append(f"tag={named(m.get(number, 7))}")
            if named(m.get(number, 3)):
                parts.append(f'description "{named(m.get(number, 3))}"')
            if named(m.get(number, 4)):
                parts.append(f'object type "{named(m.get(number, 4))}"')
            if number in types:
                parts.append(f"type {one_name(types[number])} #{types[number]}")
            if number in inside:
                parts.append(f"in {one_name(inside[number])}")
            if number in fills:
                parts.append(f"in the opening #{fills[number]} of #{voids.get(fills[number], '?')}")
            if number in voids:
                parts.append(f"cuts #{voids[number]}")
            parts += [f"of group {one_name(g)}" for g in groups[number]]
            # Attribute 5 is the placement of a product, and nothing of the kind elsewhere.
            placement = m.get(number, 5)
            if isinstance(placement, int) and m.kind(placement).endswith("PLACEMENT"):
                frame = m.frame(placement)
                parts.append(f"at {shown(frame[3])}" if frame else f"placed by #{placement} {m.kind(placement)}")
                parts += shapes(m, m.get(number, 6), frame)
            of_type = types.get(number)
            parts += [f"material {material(m, x)}" for x in materials[number] or materials.get(of_type, [])]
            # The rest of an element's own attributes (a door's height and width).
            parts += [f"attribute {i + 1} {plain(v)}" for i, v in enumerate(args[8:], 8)
                      if v is not None and kind not in _SPATIAL]
            parts += [p for s in sets[number] for p in set_lines(s)]
            if of_type:
                parts += [f"{p} (of its type)" for p in type_lines(of_type)]
            say(place, "; ".join(parts))
        except (TypeError, ValueError, IndexError, AttributeError, KeyError) as error:
            failed[f"{kind}: {type(error).__name__}"] += 1
            reading.unread.append(Unread(place, f"element not read: {type(error).__name__}: {error}"))
