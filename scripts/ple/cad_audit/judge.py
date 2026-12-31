"""Compare measurements with a drawing. Standard library only, no geometry kernel.
Every comparison is one check with its measured value and allowed range.
A check is pass, fail or review. The verdict is the worst of them.
Provenance: written here for the om-ple CAD acceptance workstream, 2026-12-31.
"""
import math

# Allowance for arithmetic, never for the part: a hole drawn 13 +/- 0.1 passes at
# 13.100000 and fails at 13.11. STL holds float32, good to 1.5e-5 mm at 160 mm.
ALLOW = {"step": 1e-6, "stl": 1e-4}
ON_ARC = 5e-4       # mm, STL corners must lie this close to the circle they describe
CLOSURE = 0.5       # mm3, STEP volume against the volume its own sizes give
SLACK_BREP = 0.01   # mm, largest STEP edge tolerance that still pins a size down
INCH = 25.4


class Checks:
    def __init__(self):
        self.rows = []

    def add(self, source, item, status, code, measured, allowed, unit, evidence):
        self.rows.append(dict(source=source, item=item, status=status, code=None if status == "pass" else code,
                              measured=measured, allowed=allowed, unit=unit, evidence=evidence))

    def within(self, source, item, code, value, lo, hi, unit, evidence, allow=None):
        slack = ALLOW[source] if allow is None else allow
        good = value is not None and lo - slack <= value <= hi + slack
        self.add(source, item, "pass" if good else "fail", code, value, [lo, hi], unit, evidence)

    def exact(self, source, item, code, value, want, evidence, bad="fail"):
        self.add(source, item, "pass" if value == want else bad, code, value, want, None, evidence)


def slab(m, holes):
    """Volume the measured sizes give, each opening as a round or a polygon."""
    size = [h - l for l, h in zip(*m["box"])]
    corners = sum((1 - math.pi / 4) * (c["radius"] or 0) ** 2 for c in m["corners"])
    taken = sum((h.get("polygon") or math.pi * h["diameter"] ** 2 / 4) * (h["z"][1] - h["z"][0]) for h in holes)
    return (size[0] * size[1] - corners) * size[2] - taken


def pair(drawn, found):
    """Nearest pairs first, so one wrong hole does not shift its neighbours."""
    near = sorted((math.dist(h["centre"], f["centre"]) + abs(h["diameter"]["nominal"] - f["diameter"]), i, f["z"], j)
                  for i, h in enumerate(drawn) for j, f in enumerate(found)
                  if math.dist(h["centre"], f["centre"]) <= h["diameter"]["nominal"] / 2)
    mine, used = {}, set()
    for _, i, _, j in near:
        if i not in mine and j not in used:
            mine[i] = j
            used.add(j)
    return mine, [f for j, f in enumerate(found) if j not in used]


def scale_hint(size, d):
    want = [d["envelope"][a]["nominal"] for a in "xyz"]
    ratios = [s / w for s, w in zip(size, want)]
    for name, factor in (("inch numbers read as mm", 1 / INCH), ("mm numbers read as inches", INCH),
                         ("metre numbers read as mm", 1e-3), ("scaled by 1000", 1e3), ("cm numbers read as mm", 0.1)):
        if all(abs(r / factor - 1) < 0.02 for r in ratios):
            return "scale", name
    if sorted(range(3), key=lambda i: size[i]) != sorted(range(3), key=lambda i: want[i]) and \
            all(abs(a - b) <= 0.02 * b for a, b in zip(sorted(size), sorted(want))):
        return "axes_swapped", "the three sizes match in another order"
    return None


def opening(c, src, d, m, h, f):
    """One drawn hole against the opening paired with it."""
    zlo, zhi = m["box"][0][2], m["box"][1][2]
    how = "round wall in the B-rep" if src == "step" else f"circle through {f['sides']} wall corners"
    r = h["diameter"]
    c.within(src, f"{h['id']} diameter", "hole_diameter", f["diameter"], r["lo"], r["hi"], "mm", how)
    c.within(src, f"{h['id']} position", "hole_position", 2 * math.dist(h["centre"], f["centre"]), 0.0,
             h["position"], "mm", f"twice the distance of ({f['centre'][0]:.4f}, {f['centre'][1]:.4f}) from the drawn centre")
    if src == "stl":
        rough = f["chord_error"] > d["chord"]
        # A few long sides among many short ones is a flat, not a coarse circle.
        flat = rough and f["uneven"] > 3
        c.add(src, f"{h['id']} chord error", "fail" if flat else "review" if rough else "pass",
              "partial_bore" if flat else "mesh_too_coarse", f["chord_error"], [0.0, d["chord"]], "mm",
              f"{f['sides']} sides, longest over median {f['uneven']:.2f}")
        c.add(src, f"{h['id']} corners on circle", "pass" if f["misfit"] <= ON_ARC else "review", "mesh_off_surface",
              f["misfit"], [0.0, ON_ARC], "mm", "largest distance of a wall corner from the fitted circle")
    c.within(src, f"{h['id']} wall share", "partial_bore", f["round_share"], 1.0, 1.0, None,
             "wall area over the area of a full wall of this size", allow=1e-3)
    hits = [z for line in f["probe"] for z in line]
    lines = f"{len(f['probe'])} upright lines inside the opening"
    if h["kind"] == "through":
        whole = abs(f["z"][0] - zlo) <= ALLOW["stl"] and abs(f["z"][1] - zhi) <= ALLOW["stl"]
        c.add(src, f"{h['id']} wall height", "pass" if whole else "fail", "partial_bore", f["z"], [zlo, zhi], "mm",
              "height span of the wall against the part's")
        c.add(src, f"{h['id']} clear line", "fail" if hits else "pass", "bore_blocked", sorted(set(round(z, 4) for z in hits)),
              [], "mm", f"{lines}, heights where they meet the part")
        return
    top = h["face"] == "+z"
    mouth = zhi if top else zlo
    opens = abs((f["z"][1] if top else f["z"][0]) - mouth) <= ALLOW["stl"]
    c.add(src, f"{h['id']} mouth", "pass" if opens else "fail", "pocket_face", f["z"], h["face"], "mm",
          "the wall reaches the drawn face")
    if not opens:
        return
    first = [(max(line) if top else min(line)) if line else None for line in f["probe"]]
    if None in first:
        c.add(src, f"{h['id']} depth", "fail", "hole_depth", None, [h["depth"]["lo"], h["depth"]["hi"]], "mm",
              f"{lines}, and one meets no floor")
        return
    deep = [abs(mouth - z) for z in first] + [f["z"][1] - f["z"][0]]
    for name, value in (("least depth", min(deep)), ("greatest depth", max(deep))):
        c.within(src, f"{h['id']} {name}", "hole_depth", value, h["depth"]["lo"], h["depth"]["hi"], "mm",
                 f"{lines} and the wall height")


def geometry(c, src, d, m):
    """Checks that read alike for both files."""
    lo, hi = m["box"]
    size = [b - a for a, b in zip(lo, hi)]
    hint = scale_hint(size, d)
    if hint:
        c.add(src, "scale and axes", "fail", hint[0], size, [d["envelope"][a]["nominal"] for a in "xyz"], "mm", hint[1])
    for i, a in enumerate("xyz"):
        r = d["envelope"][a]
        c.within(src, f"size {a}", "envelope", size[i], r["lo"], r["hi"], "mm", "bounding box of the part")
        c.within(src, f"centre {a}", "datum", (lo[i] + hi[i]) / 2, -d["datum_tolerance"], d["datum_tolerance"], "mm",
                 "middle of the bounding box in file coordinates")
    # A surface of an unknown kind may be the feature that seems lost.
    soft = "review" if m.get("unsupported") else "fail"
    r = d["corner_radius"]
    if r:
        if src == "step":
            c.exact(src, "rounded corners", "corner_radius", len(m["corners"]), 4, "quarter-round walls tangent to two sides", soft)
        for k in m["corners"]:
            name = f"corner ({k['at'][0]:+d}, {k['at'][1]:+d})"
            if k["radius"] is None:
                c.add(src, name, "review", "mesh_too_coarse", None, [r["lo"], r["hi"]], "mm", "under three corners on the arc")
                continue
            c.within(src, name, "corner_radius", k["radius"], r["lo"], r["hi"], "mm", "radius of the outer corner",
                     allow=ON_ARC if src == "stl" else None)
            if src == "stl" and k["radius"]:
                c.add(src, f"{name} arc", "pass" if k["misfit"] <= 4 * ON_ARC else "fail", "undrawn_feature", k["misfit"],
                      [0.0, 4 * ON_ARC], "mm", "largest distance of an outline corner from the arc or its tangents")
                c.add(src, f"{name} chord error", "pass" if k["chord_error"] <= d["chord"] else "review", "mesh_too_coarse",
                      k["chord_error"], [0.0, d["chord"]], "mm", "arc height of the longest side")
    elif src == "step":
        c.exact(src, "square corners", "undrawn_feature", len(m["corners"]), 0, "quarter-round walls")
    else:
        c.exact(src, "square corners", "undrawn_feature", [k["radius"] for k in m["corners"]], [0.0] * 4, "outline corners off the sides")
    mine, spare = pair(d["holes"], m["holes"])
    for i, h in enumerate(d["holes"]):
        if i in mine:
            opening(c, src, d, m, h, m["holes"][mine[i]])
        else:
            c.add(src, h["id"], soft, "hole_missing", None, h["centre"], "mm", "no round opening near the drawn centre")
    for f in spare:
        c.add(src, "undrawn opening", "fail", "undrawn_feature", f["diameter"], None, "mm",
              f"at ({f['centre'][0]:.4f}, {f['centre'][1]:.4f}), z {f['z'][0]:.4f} to {f['z'][1]:.4f}")
    c.exact(src, "unexplained faces", "undrawn_feature", m["unexplained"], [], "faces that are no part of the plate, its corners or its openings")
    if not m.get("unsupported"):
        want = slab(m, m["holes"])
        if src == "step":
            room = CLOSURE
        else:
            # Corner arcs are chords here, so the mesh may hold less than the round corners.
            # A chord cuts off under 2/3 of its arc height times its length, and each arc is a quarter turn.
            room = CLOSURE + 1e-5 * size[0] * size[1] + size[2] * sum(
                1.1 * k["radius"] * k["chord_error"] for k in m["corners"] if k["radius"])
        c.within(src, "volume closure", "volume", m["volume"] - want, -room, room, "mm3",
                 f"measured {m['volume']:.4f} against {want:.4f} from the measured sizes", allow=0)
    return mine


def step(c, d, m):
    known = {"millimetre", "millimeter", "inch", "metre", "meter", "centimetre", "centimeter", "foot"}
    units = m["file_units"]
    c.add("step", "declared length unit", "pass" if len(units) == 1 and units[0] in known else "review", "units_unclear",
          units, sorted(known), None, "unit named in the file, converted to mm by OpenCascade")
    c.exact("step", "shapes read", "partial_read", m["roots_read"], m["roots"], "root shapes transferred")
    c.exact("step", "read as written", "step_repaired", m["reader_notes"], [], "warnings of OpenCascade, which mends a file while reading it", "review")
    c.exact("step", "solid count", "body_count", m["bodies"], 1, "solids in the file")
    c.exact("step", "loose geometry", "loose_geometry", m["loose"], 0, "shells, faces, edges and points outside a solid")
    c.exact("step", "valid solid", "invalid_solid", m["valid"], True, "BRepCheck_Analyzer")
    c.add("step", "edge tolerance", "pass" if m["brep_tolerance"] <= SLACK_BREP else "review", "loose_tolerance",
          m["brep_tolerance"], [0.0, SLACK_BREP], "mm", "largest tolerance stored in the B-rep")
    if m["bodies"] != 1:
        return None
    c.exact("step", "surface types", "unsupported_surface", m["unsupported"], [], "surfaces that are no plane, cylinder, cone, sphere or torus", "review")
    if m["volume"] <= 0:
        c.add("step", "volume", "fail", "invalid_solid", m["volume"], None, "mm3", "the solid is inside out")
        return None
    return geometry(c, "step", d, m)


def stl(c, d, m):
    if m["open_edges"] or m["crowded_edges"]:
        soft = m["closes_when_welded"]
        c.add("stl", "closed skin", "review" if soft else "fail", "mesh_needs_weld" if soft else "mesh_open",
              dict(open_edges=m["open_edges"], crowded_edges=m["crowded_edges"]), dict(open_edges=0, crowded_edges=0), None,
              "sides used once each way" + (", closed after joining corners within 1e-4 mm" if soft else ""))
        return None
    c.add("stl", "closed skin", "pass", None, dict(open_edges=0, crowded_edges=0), dict(open_edges=0, crowded_edges=0), None,
          "every triangle side is used once each way")
    c.exact("stl", "body count", "body_count", m["bodies"], 1, "groups of triangles joined by a side")
    if m["volume"] <= 0:
        c.add("stl", "volume", "fail", "mesh_inside_out", m["volume"], None, "mm3", "triangles wind inward")
        return None
    c.exact("stl", "stored normals", "normals_disagree", m["normals_against"], 0, "facet normals against the winding", "review")
    if m["bodies"] != 1:
        return None
    return geometry(c, "stl", d, m)


def agree(c, d, a, b, ma, mb):
    """A stale mesh can meet the drawing and still not be this part."""
    room = d["agree"]

    def same(item, x, y, near=ALLOW["stl"]):
        if x is None or y is None:
            return
        c.add("both", item, "pass" if abs(x - y) <= room + near else "fail", "stl_differs_from_step", y - x, [-room, room], "mm",
              f"STL {y:.5f} against STEP {x:.5f}")
    for i, name in enumerate("xyz"):
        same(f"{name} low side", a["box"][0][i], b["box"][0][i])
        same(f"{name} high side", a["box"][1][i], b["box"][1][i])
    for i, h in enumerate(d["holes"]):
        if i in ma and i in mb:
            f, g = a["holes"][ma[i]], b["holes"][mb[i]]
            same(f"{h['id']} diameter", f["diameter"], g["diameter"])
            same(f"{h['id']} centre x", f["centre"][0], g["centre"][0])
            same(f"{h['id']} centre y", f["centre"][1], g["centre"][1])
            same(f"{h['id']} low end", f["z"][0], g["z"][0])
            same(f"{h['id']} high end", f["z"][1], g["z"][1])
    radii = {tuple(k["at"]): k["radius"] for k in a["corners"]}
    for k in b["corners"]:
        same(f"corner ({k['at'][0]:+d}, {k['at'][1]:+d}) radius", radii.get(tuple(k["at"])), k["radius"], ON_ARC)


def verdict(rows):
    states = {r["status"] for r in rows}
    return "fail" if "fail" in states else "review" if "review" in states or not rows else "pass"
