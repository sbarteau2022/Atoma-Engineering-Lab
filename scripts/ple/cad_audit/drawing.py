"""Read and check a machine-readable drawing. Standard library only.
Provenance: written here for the om-ple CAD acceptance workstream, 2026-12-31.
"""
from decimal import Decimal, DecimalException
import json
import math

SCHEMA = "ple-cad-audit/1"
MAX_HOLES = 200


class Unsupported(ValueError):
    """The drawing asks for something this checker cannot decide."""


def _pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise Unsupported(f"key given twice: {key}")
        out[key] = value
    return out


def _constant(name):
    raise Unsupported(f"not a number: {name}")


def _keys(value, need, where, optional=()):
    if not isinstance(value, dict):
        raise Unsupported(f"{where} must be an object")
    missing, extra = set(need) - set(value), set(value) - set(need) - set(optional)
    if missing or extra:
        raise Unsupported(f"{where}: missing {sorted(missing)}, not understood {sorted(extra)}")


def _number(value, where):
    if isinstance(value, bool) or not isinstance(value, (int, Decimal)):
        raise Unsupported(f"{where} must be a number")
    value = Decimal(value)
    if not value.is_finite() or value.copy_abs() > 100000 or (value and value.adjusted() < -300):
        raise Unsupported(f"{where} is out of range")
    return value


def _positive(value, where):
    value = _number(value, where)
    if value <= 0:
        raise Unsupported(f"{where} must be above zero")
    return value


def _range(value, where):
    """Limits in exact decimals, so 13 + 0.1 is 13.1."""
    _keys(value, ("nominal", "minus", "plus"), where)
    nominal = _number(value["nominal"], where)
    minus, plus = _number(value["minus"], where), _number(value["plus"], where)
    if minus < 0 or plus < 0 or nominal - minus <= 0:
        raise Unsupported(f"{where}: limits must be above zero and hold the nominal")
    return {"nominal": float(nominal), "lo": float(nominal - minus), "hi": float(nominal + plus)}


def _hole(value, where):
    kind = value.get("kind") if isinstance(value, dict) else None
    need = ["id", "kind", "centre", "diameter", "position_tolerance_diameter"]
    if kind == "blind":
        need += ["face", "depth"]
    elif kind != "through":
        raise Unsupported(f"{where}: kind {kind!r}")
    _keys(value, need, where)
    if not isinstance(value["id"], str) or not value["id"]:
        raise Unsupported(f"{where}: id")
    centre = value["centre"]
    if not isinstance(centre, list) or len(centre) != 2:
        raise Unsupported(f"{where}: centre must be [x, y]")
    hole = {"id": value["id"], "kind": kind,
            "centre": [float(_number(c, f"{where} centre")) for c in centre],
            "diameter": _range(value["diameter"], f"{where} diameter"),
            "position": float(_positive(value["position_tolerance_diameter"], f"{where} position"))}
    if kind == "blind":
        if value["face"] not in ("+z", "-z"):
            raise Unsupported(f"{where}: face {value['face']!r}")
        hole.update(face=value["face"], depth=_range(value["depth"], f"{where} depth"))
    return hole


def _apart(d):
    """Holes must stay clear of each other and the edge at every allowed size."""
    reach = [(h, h["diameter"]["hi"] / 2 + h["position"] / 2) for h in d["holes"]]
    corner = d["corner_radius"]["hi"] if d["corner_radius"] else 0.0
    half = [d["envelope"][a]["lo"] / 2 - d["datum_tolerance"] for a in "xy"]
    if corner >= min(half):
        raise Unsupported("the corner radius leaves no straight side")
    for i, (h, r) in enumerate(reach):
        x, y = (abs(c) for c in h["centre"])
        inside = x + r < half[0] and y + r < half[1]
        cx, cy = half[0] - corner, half[1] - corner
        if x > cx and y > cy and math.hypot(x - cx, y - cy) + r >= corner:
            inside = False
        if not inside:
            raise Unsupported(f"hole {h['id']} can break the outline")
        if h["kind"] == "blind" and h["depth"]["hi"] >= d["envelope"]["z"]["lo"]:
            raise Unsupported(f"hole {h['id']} can break through")
        for other, s in reach[:i]:
            if math.dist(h["centre"], other["centre"]) <= r + s:
                raise Unsupported(f"holes {h['id']} and {other['id']} can meet")


def parse(text):
    try:
        raw = json.loads(text, parse_float=Decimal, parse_constant=_constant, object_pairs_hook=_pairs)
    except (ValueError, DecimalException, RecursionError) as fault:
        raise Unsupported(f"not JSON: {fault}") from None
    _keys(raw, ("schema", "name", "units", "axes", "datum", "envelope", "holes", "solids", "mesh"),
          "drawing", ("corner_radius",))
    if raw["schema"] != SCHEMA:
        raise Unsupported(f"schema {raw['schema']!r}")
    if raw["units"] != "mm":
        raise Unsupported(f"units {raw['units']!r}")
    if raw["solids"] != 1 or isinstance(raw["solids"], bool):
        raise Unsupported("only a drawing of one solid is understood")
    _keys(raw["axes"], "xyz", "axes")
    axes = raw["axes"]
    if (axes["x"] != "length" or axes["y"] != "width"
            or axes["z"] not in ("height", "thickness", "thickness, the pocket opens on the +z face")):
        raise Unsupported("expected x length, y width and z thickness or height")
    if axes["z"].endswith("+z face") and isinstance(raw["holes"], list):
        if any(isinstance(h, dict) and h.get("kind") == "blind" and h.get("face") != "+z"
               for h in raw["holes"]):
            raise Unsupported("pocket face contradicts the z axis note")
    _keys(raw["datum"], ("origin", "tolerance"), "datum")
    if raw["datum"]["origin"] != "envelope_centre":
        raise Unsupported(f"datum origin {raw['datum']['origin']!r}")
    _keys(raw["envelope"], "xyz", "envelope")
    _keys(raw["mesh"], ("units", "max_chord_error", "max_step_difference"), "mesh")
    if raw["mesh"]["units"] != "mm":
        raise Unsupported(f"mesh units {raw['mesh']['units']!r}")
    if not isinstance(raw["holes"], list) or len(raw["holes"]) > MAX_HOLES:
        raise Unsupported(f"holes must be a list of at most {MAX_HOLES}")
    d = {"name": str(raw["name"]), "units": "mm",
         "datum_tolerance": float(_positive(raw["datum"]["tolerance"], "datum tolerance")),
         "envelope": {a: _range(raw["envelope"][a], f"envelope {a}") for a in "xyz"},
         "corner_radius": _range(raw["corner_radius"], "corner_radius") if "corner_radius" in raw else None,
         "holes": [_hole(h, f"holes[{i}]") for i, h in enumerate(raw["holes"])],
         "chord": float(_positive(raw["mesh"]["max_chord_error"], "max_chord_error")),
         "agree": float(_positive(raw["mesh"]["max_step_difference"], "max_step_difference"))}
    ids = [h["id"] for h in d["holes"]]
    if len(set(ids)) != len(ids):
        raise Unsupported("a hole id is used twice")
    _apart(d)
    return d
