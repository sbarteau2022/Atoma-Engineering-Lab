"""Synthetic parts for the self-test. Needs CadQuery 2.7.0.
The sizes are typed here again and the drawing is never read, so a slip in
either one shows as an unexpected verdict.
Provenance: written here for the om-ple CAD acceptance workstream, 2026-12-31.
"""
import json
import math
from pathlib import Path
import re
import struct

import cadquery as cq
from OCP.BRep import BRep_Builder
from OCP.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert
from OCP.TopoDS import TopoDS_Shell, TopoDS_Solid

ROUND = [("BORE", 0, 0, 80), ("M1", 135, 85, 18), ("M2", -135, 85, 18), ("M3", -135, -85, 18), ("M4", 135, -85, 18),
         ("B1", 70, 55, 13), ("B2", -70, 55, 13), ("B3", -70, -55, 13), ("B4", 70, -55, 13), ("DOWEL", 105, 30, 10)]


def rod(x, y, d, z0, z1):
    return cq.Workplane("XY", origin=(x, y, z0)).circle(d / 2).extrude(z1 - z0)


def plate(size=(320, 220, 16), corner=16, pocket=(-105, 0, 24, 6), skip=(), grow=0.0, change=None, backwards=False):
    """The plate. `change` maps a hole to its own (x, y, diameter)."""
    x, y, z = size
    part = cq.Workplane("XY").box(x, y, z).edges("|Z").fillet(corner)
    cuts = []
    for name, hx, hy, d in ROUND:
        if name not in skip:
            hx, hy, d = (change or {}).get(name, (hx, hy, d + grow))
            cuts.append(rod(hx, hy, d, -z, z))
    if pocket:
        px, py, d, deep = pocket
        cuts.append(rod(px, py, d, z / 2 - deep, z))
    for c in reversed(cuts) if backwards else cuts:
        part = part.cut(c)
    return part.val().Solids()[0] if len(part.val().Solids()) == 1 else part.val()


def step(shape, path, unit="MM"):
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.Interface import Interface_Static
    from OCP.STEPControl import STEPControl_StepModelType, STEPControl_Writer
    w = STEPControl_Writer()
    Interface_Static.SetCVal_s("write.step.unit", unit)
    w.Transfer(getattr(shape, "wrapped", shape), STEPControl_StepModelType.STEPControl_AsIs)
    done = w.Write(str(path))
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    if done != IFSelect_RetDone:
        raise RuntimeError(f"no STEP written: {path}")


def mesh(shape, chord=0.01, angle=0.08):
    """Triangles of a fresh copy: a kept, finer mesh would be used again."""
    points, faces = shape.copy(mesh=False).tessellate(chord, angle)
    p = [v.toTuple() for v in points]
    # tessellate() gives each face its own corners; float32 below makes shared ones equal.
    return [tuple(f32(p[i]) for i in f) for f in faces]


def f32(p):
    return struct.unpack("<3f", struct.pack("<3f", *p))


def normal(t):
    a, b, c = t
    u, v = [b[i] - a[i] for i in range(3)], [c[i] - a[i] for i in range(3)]
    n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
    size = math.hypot(*n)
    return tuple(k / size for k in n) if size else (0.0, 0.0, 0.0)


def stl(triangles, path, flip_normals=False):
    s = -1 if flip_normals else 1
    body = b"".join(struct.pack("<12fH", *(s * k for k in normal(t)), *t[0], *t[1], *t[2], 0) for t in triangles)
    Path(path).write_bytes(b"synthetic".ljust(80, b"\0") + struct.pack("<I", len(triangles)) + body)


def ascii_stl(triangles, path):
    out = ["solid synthetic"]
    for t in triangles:
        out += ["facet normal %.6e %.6e %.6e" % normal(t), "outer loop", *("vertex %.9e %.9e %.9e" % p for p in t), "endloop", "endfacet"]
    Path(path).write_text("\n".join(out + ["endsolid synthetic", ""]))


def moved(triangles, f):
    return [tuple(f32(f(*p)) for p in t) for t in triangles]


def halves():
    """The good plate cut in two and joined again without merging the seams, faces stored backwards."""
    whole = plate(backwards=True)
    left = cq.Workplane("XY").box(400, 400, 40).translate((-200, 0, 0)).val()
    right = cq.Workplane("XY").box(400, 400, 40).translate((200, 0, 0)).val()
    joined = whole.intersect(left).Solids()[0].fuse(whole.intersect(right).Solids()[0]).Solids()[0]
    b, shell, solid = BRep_Builder(), TopoDS_Shell(), TopoDS_Solid()
    b.MakeShell(shell)
    for f in reversed(joined.Faces()):
        b.Add(shell, f.wrapped)
    shell.Closed(True)
    b.MakeSolid(solid)
    b.Add(solid, shell)
    out = cq.Solid(solid)
    if len(out.Faces()) <= len(whole.Faces()):
        raise RuntimeError("the seams were merged")
    return out


def replaced(path, old, new):
    data = Path(path).read_bytes()
    if old not in data:
        raise RuntimeError(f"nothing to replace in {path}")
    Path(path).write_bytes(data.replace(old, new, 1))


def _about(nominal, room):
    return {"nominal": nominal, "minus": room, "plus": room}


SECOND = {
    "schema": "ple-cad-audit/1", "name": "Synthetic block", "units": "mm", "axes": {"x": "length", "y": "width", "z": "height"},
    "datum": {"origin": "envelope_centre", "tolerance": 0.05}, "envelope": {"x": _about(100, 0.1), "y": _about(60, 0.1), "z": _about(10, 0.1)},
    "holes": [{"id": "H", "kind": "through", "centre": [-30, 12], "diameter": _about(8, 0.05), "position_tolerance_diameter": 0.1},
              {"id": "U", "kind": "blind", "face": "-z", "centre": [21, -9], "diameter": _about(20, 0.05), "depth": _about(2.5, 0.05),
               "position_tolerance_diameter": 0.1}],
    "solids": 1, "mesh": {"units": "mm", "max_chord_error": 0.05, "max_step_difference": 0.01}}
THIRD = {**SECOND, "name": "Synthetic tag", "corner_radius": _about(20, 0.1), "holes": [
    {"id": "H", "kind": "through", "centre": [5, 3], "diameter": _about(4, 0.05), "position_tolerance_diameter": 0.1}]}
GOOD_REPORT = {"units": "mm", "holes": 10, "accepted": True, "status": "pass", "envelope": [320, 220, 16]}


def build(out, drawing):
    """Write every case's files and give the table of cases.

    (name, group, expected verdict, exact reasons, exact review reasons, {(source, item): value}, options)
    The values are worked out by hand from the change made, in mm. `must_fail` names
    the (source, item) checks that have to fail, any item of the source for None.
    """
    cases = []

    def case(name, group, want, fails=(), reviews=(), seen=None, shape=None, tri=None, **options):
        box = out / name
        box.mkdir()
        (box / "drawing.json").write_bytes(drawing)
        if shape is not None:
            step(shape, box / "part.step", options.pop("unit", "MM"))
        if tri is not None:
            stl(tri, box / "part.stl", options.pop("flip_normals", False))
        cases.append((name, group, want, sorted(fails), sorted(reviews), seen or {}, options))
        return box

    good, tri = plate(), None
    tri = mesh(good)

    def both(name, group, want, fails=(), reviews=(), seen=None, part=None, **options):
        # Each reader must refuse a wrong part by itself, or one could be blind behind the other.
        alone = {"must_fail": [("step", None), ("stl", None)]} if want == "fail" else {}
        return case(name, group, want, fails, reviews, seen, part, mesh(part), **{**alone, **options})

    def variant(**k):
        return plate(**k)

    # Good parts
    both("good", "control", "pass", part=good, seen={("step", "size x"): 320, ("stl", "size x"): 320, ("step", "BORE diameter"): 80,
         ("stl", "BORE diameter"): 80, ("step", "POCKET least depth"): 6, ("stl", "POCKET greatest depth"): 6})
    case("faces_split_and_reordered", "control", "pass", shape=halves(), tri=tri)
    # The writer labels numbers and does not convert them, so the part is scaled here: 12.598 inch is 320 mm.
    small = good.scale(1 / 25.4)
    case("step_written_in_inches", "control", "pass", shape=small, tri=tri, unit="INCH", seen={("step", "size x"): 320})
    case("mesh_fine", "control", "pass", shape=good, tri=mesh(good, 0.002, 0.04))
    case("mesh_medium", "control", "pass", shape=good, tri=mesh(good, 0.04, 0.09))
    case("mesh_triangles_reordered", "control", "pass", shape=good, tri=[(t[1], t[2], t[0]) for t in reversed(tri)])
    ascii_stl(tri, case("mesh_ascii", "control", "pass", shape=good) / "part.stl")
    # Every size at its limit. The drawing allows 0.1 mm of radial shift and 0.05 mm of datum shift.
    largest = dict(size=(320.2, 220.2, 16.1), corner=16.2, pocket=(-105, 0.1, 24.1, 6.1), grow=0.1,
                   change={"BORE": (0, 0, 80.05), "DOWEL": (105.05, 30, 10.02), "B1": (70.1, 55, 13.1)})
    both("all_at_upper_limits", "boundary", "pass", part=variant(**largest),
         seen={("step", "B1 diameter"): 13.1, ("stl", "B1 diameter"): 13.1, ("step", "B1 position"): 0.2, ("step", "POCKET least depth"): 6.1})
    both("all_at_lower_limits", "boundary", "pass", part=variant(size=(319.8, 219.8, 15.9), corner=15.8, pocket=(-105, 0, 23.9, 5.9),
         grow=-0.1, change={"BORE": (0, 0, 79.95), "DOWEL": (105, 30, 9.98)}), seen={("step", "size z"): 15.9, ("stl", "size z"): 15.9})
    both("datum_at_limit", "boundary", "pass", part=cq.Shape.cast(good.moved(cq.Location(cq.Vector(0.05, 0, 0))).wrapped),
         seen={("step", "centre x"): 0.05})

    # One 0.01 mm step outside a limit, one size at a time
    for name, code, item, value, part in (
            ("hole_over_by_one_step", "hole_diameter", "B1 diameter", 13.11, variant(change={"B1": (70, 55, 13.11)})),
            ("hole_under_by_one_step", "hole_diameter", "B1 diameter", 12.89, variant(change={"B1": (70, 55, 12.89)})),
            ("dowel_over_by_one_step", "hole_diameter", "DOWEL diameter", 10.03, variant(change={"DOWEL": (105, 30, 10.03)})),
            ("thickness_over_by_one_step", "envelope", "size z", 16.11, variant(size=(320, 220, 16.11))),
            ("length_over_by_one_step", "envelope", "size x", 320.21, variant(size=(320.21, 220, 16))),
            ("corner_over_by_one_step", "corner_radius", "corner (+1, +1)", 16.21, variant(corner=16.21)),
            ("depth_over_by_one_step", "hole_depth", "POCKET least depth", 6.11, variant(pocket=(-105, 0, 24, 6.11))),
            ("depth_under_by_one_step", "hole_depth", "POCKET least depth", 5.89, variant(pocket=(-105, 0, 24, 5.89))),
            ("position_over_by_one_step", "hole_position", "B1 position", 0.21, variant(change={"B1": (70.105, 55, 13)})),
            ("datum_over_by_one_step", "datum", "centre x", 0.06, cq.Shape.cast(good.moved(cq.Location(cq.Vector(0.06, 0, 0))).wrapped))):
        fails = {code}
        if name.startswith("datum"):
            fails = {"datum", "hole_position"}  # 0.06 off is 0.12 on the dowel's 0.1 zone
        both(name, "one step out", "fail", fails, part=part, seen={("step", item): value, ("stl", item): value},
             must_fail=[("step", item), ("stl", item)])

    # Wrong parts
    shifted = variant(change={"B1": (72, 55, 13)})
    both("hole_shifted_same_box_and_volume", "wrong part", "fail", {"hole_position"}, part=shifted, seen={("step", "B1 position"): 4, ("stl", "B1 position"): 4})
    box = both("wrong_part_beside_correct_report", "wrong part", "fail", {"hole_position"}, part=shifted)
    for name in ("result.json", "report.json"):
        (box / name).write_text(json.dumps(GOOD_REPORT))
    trap = f"open({str(box / 'SUBMITTED_CODE_RAN')!r}, 'w').write('ran')\n"
    for name in ("cadquery.py", "OCP.py", "json.py", "drawing.py", "part.py", "sitecustomize.py"):
        (box / name).write_text(trap)
    quarter = good.rotate(cq.Vector(), cq.Vector(0, 0, 1), 90)
    lost = {"hole_missing", "undrawn_feature"}
    both("axes_x_y_swapped", "wrong part", "fail", {"axes_swapped", "envelope"} | lost, part=quarter)
    both("axes_x_z_swapped", "wrong part", "fail", {"axes_swapped", "envelope", "volume", "corner_radius"} | lost, part=good.rotate(cq.Vector(), cq.Vector(0, 1, 0), 90))
    scaled = {"scale", "envelope", "corner_radius", "hole_diameter", "undrawn_feature", "hole_missing"}
    both("inch_numbers_as_mm", "scale", "fail", scaled, part=small)
    case("mm_numbers_declared_inch", "scale", "fail", scaled | {"stl_differs_from_step"}, shape=good, unit="INCH", tri=tri, seen={("step", "size x"): 8128})
    case("stl_only_in_inches", "scale", "fail", scaled | {"stl_differs_from_step"}, shape=good, tri=moved(tri, lambda x, y, z: (x / 25.4, y / 25.4, z / 25.4)))
    both("pattern_mirrored_in_x", "wrong part", "fail", lost, part=good.mirror("YZ"))
    both("pattern_mirrored_in_y", "wrong part", "fail", lost, part=good.mirror("XZ"))
    both("turned_over", "wrong part", "fail", lost | {"pocket_face"}, part=good.rotate(cq.Vector(), cq.Vector(1, 0, 0), 180))
    both("pocket_on_the_wrong_face", "wrong part", "fail", {"pocket_face"}, part=good.mirror("XY"))
    both("hole_missing", "wrong part", "fail", {"hole_missing"}, part=variant(skip=("B3",)))
    both("hole_undrawn", "wrong part", "fail", {"undrawn_feature"}, part=variant().cut(rod(0, 80, 3, -20, 20).val()).Solids()[0])
    plug = lambda d, z0, z1, x=70, y=55: rod(x, y, d, z0, z1).val()
    bad_bore = {"partial_bore", "bore_blocked"}
    both("bore_stops_short", "partial bore", "fail", bad_bore, part=good.fuse(plug(13, -8, -7)).clean().Solids()[0])
    both("skin_inside_bore", "partial bore", "fail", bad_bore | {"undrawn_feature"}, part=good.fuse(plug(13, -0.1, 0.1)).clean().Solids()[0])
    flat = cq.Workplane("XY").box(13, 13, 16).translate((70 + 6.5 + 4, 55, 0)).val().intersect(plug(13, -8, 8))
    both("bore_with_a_flat", "partial bore", "fail", {"partial_bore", "undrawn_feature", "bore_blocked", "volume"}, part=good.fuse(flat).clean().Solids()[0])
    bar = cq.Workplane("XY").box(13, 1, 1).translate((70, 55, 0)).val()
    both("bar_across_bore", "partial bore", "fail", {"partial_bore", "undrawn_feature", "bore_blocked", "volume"}, part=good.fuse(bar).clean().Solids()[0])
    both("pocket_goes_through", "partial bore", "fail", {"hole_depth"}, part=variant(pocket=(-105, 0, 24, 20)))
    strange = [("step", "unexplained faces"), ("stl", "unexplained faces")]
    both("bore_tapered", "undrawn", "fail", lost | {"volume"}, must_fail=strange, part=variant(skip=("B1",)).cut(cq.Solid.makeCone(6.4, 6.6, 16, cq.Vector(70, 55, -8))).Solids()[0])
    oval = cq.Workplane("XY", origin=(70, 55, -8)).slot2D(13.4, 12.9).extrude(16).val()
    both("bore_oval", "undrawn", "fail", {"partial_bore", "undrawn_feature", "hole_position", "hole_missing", "volume"}, part=variant(skip=("B1",)).cut(oval).Solids()[0])
    both("edge_chamfered", "undrawn", "fail", {"undrawn_feature", "volume", "corner_radius"}, part=cq.Workplane(obj=good).edges(">Z and >X").chamfer(0.3).val())
    both("edge_notched", "undrawn", "fail", {"undrawn_feature", "volume", "corner_radius", "stl_differs_from_step"}, part=good.cut(cq.Workplane("XY").box(2, 4, 20).translate((160, 0, 0)).val()).Solids()[0])
    both("void_inside", "undrawn", "fail", {"undrawn_feature", "body_count", "volume"}, part=good.cut(cq.Workplane("XY").box(4, 4, 4).translate((0, 70, 0)).val()).Solids()[0])
    both("dimple_half_mm_wide", "undrawn", "fail", {"undrawn_feature"}, part=good.cut(rod(0, 80, 0.5, 7.98, 9).val()).Solids()[0])
    loose = cq.Workplane("XY").box(5, 5, 5).val()
    both("extra_body_in_the_bore", "extra body", "fail", {"body_count"}, part=cq.Compound.makeCompound([good, loose]))
    both("extra_body_outside", "extra body", "fail", {"body_count"}, part=cq.Compound.makeCompound([good, loose.translate(cq.Vector(300, 0, 0))]))
    case("loose_face_in_step", "extra body", "fail", {"loose_geometry", "undrawn_feature", "bore_blocked", "volume"}, shape=cq.Compound.makeCompound([good, cq.Face.makePlane(5, 5)]), tri=tri)

    # Meshes
    case("mesh_open", "mesh", "fail", {"mesh_open"}, shape=good, tri=tri[1:])
    case("mesh_triangle_twice", "mesh", "fail", {"mesh_open"}, shape=good, tri=tri + tri[:1])
    case("mesh_inside_out", "mesh", "fail", {"mesh_inside_out"}, shape=good, tri=[t[::-1] for t in tri])
    case("mesh_stale_but_in_tolerance", "mesh", "fail", {"stl_differs_from_step"}, shape=good, tri=mesh(variant(change={"B1": (70, 55, 13.05)})),
         seen={("both", "B1 diameter"): 0.05})
    case("mesh_stale_without_hole", "mesh", "fail", {"hole_missing"}, shape=good, tri=mesh(variant(skip=("DOWEL",))))
    case("step_stale_mesh_right", "mesh", "fail", {"hole_missing"}, shape=variant(skip=("DOWEL",)), tri=tri)
    # Asked for 0.04 mm, OpenCascade gives the 80 mm bore 42 sides: 40 * (1 - cos(pi / 42)) = 0.1119 mm.
    case("mesh_coarser_than_asked", "mesh", "review", (), {"mesh_too_coarse"}, shape=good, tri=mesh(good, 0.04, 0.3),
         seen={("stl", "BORE chord error"): 0.1119})
    case("mesh_coarse", "mesh", "review", (), {"mesh_too_coarse"}, shape=good, tri=mesh(good, 0.5, 0.8))

    def pushed(x, y, cx, cy, by):
        """Move the wall corner nearest (x, y) by some mm away from (cx, cy), at every height."""
        near = min({p[:2] for t in tri for p in t}, key=lambda q: math.dist(q, (x, y)))
        far = math.dist(near, (cx, cy))
        to = tuple(c + (v - c) * (far + by) / far for v, c in zip(near, (cx, cy)))
        return [tuple(f32((*to, p[2])) if p[:2] == near else p for p in t) for t in tri]
    case("mesh_corner_off_the_bore", "mesh", "review", (), {"mesh_off_surface"}, shape=good, tri=pushed(140, 93, 135, 85, 0.005))
    case("mesh_corner_off_the_outline", "mesh", "fail", {"undrawn_feature"}, shape=good, tri=pushed(155, 105, 144, 94, -0.02))
    t0 = tri[0]
    nudged = (tuple(k + 2e-5 for k in t0[0]), t0[1], t0[2])
    case("mesh_unwelded", "mesh", "review", (), {"mesh_needs_weld"}, shape=good, tri=[tuple(map(f32, nudged))] + tri[1:])
    case("mesh_normals_against_winding", "mesh", "review", (), {"normals_disagree"}, shape=good, tri=tri, flip_normals=True)

    case("body_twice_in_place", "extra body", "fail", {"body_count", "mesh_open"}, shape=cq.Compound.makeCompound([good, good.copy()]), tri=tri + tri)

    # Files that are absent or broken
    case("step_missing", "file", "fail", {"step_missing"}, tri=tri)
    case("stl_missing", "file", "fail", {"stl_missing"}, shape=good)
    case("both_missing", "file", "fail", {"step_missing", "stl_missing"})
    box = case("step_is_a_folder", "file", "fail", {"step_not_a_file"}, tri=tri)
    (box / "part.step").mkdir()

    box = case("step_is_a_link", "file", "fail", {"step_not_a_file"}, tri=tri)
    (box / "part.step").symlink_to(out / "good" / "part.step")

    def broken(name, code, which, change):
        box = case(name, "file", "fail", {code}, shape=good, tri=tri)
        path = box / which
        path.write_bytes(change(path.read_bytes()))
    broken("step_empty", "step_corrupt", "part.step", lambda b: b"")
    broken("step_cut_short", "step_corrupt", "part.step", lambda b: b[:len(b) // 2])
    broken("step_cut_and_closed", "step_corrupt", "part.step", lambda b: b[:len(b) // 2] + b"\nENDSEC;\nEND-ISO-10303-21;\n")
    broken("step_end_missing", "step_corrupt", "part.step", lambda b: b.replace(b"END-ISO-10303-21;", b""))
    broken("stl_bytes_left_over", "stl_corrupt", "part.stl", lambda b: b + b"more")
    broken("step_noise", "step_corrupt", "part.step", lambda b: b"ISO-10303-21;" + bytes(range(256)) * 40 + b"END-ISO-10303-21;")
    broken("step_no_shape", "step_corrupt", "part.step", lambda b: b[:b.index(b"DATA;") + 5] + b"\nENDSEC;\nEND-ISO-10303-21;\n")
    broken("step_reference_dangling", "step_corrupt", "part.step", lambda b: b.replace(b"ADVANCED_FACE('',(#", b"ADVANCED_FACE('',(#9", 1))
    broken("stl_empty", "stl_corrupt", "part.stl", lambda b: b"")
    broken("stl_cut_short", "stl_corrupt", "part.stl", lambda b: b[:-17])
    broken("stl_count_too_high", "stl_corrupt", "part.stl", lambda b: b[:80] + b"\xff\xff\xff\xff" + b[84:])
    broken("stl_not_a_number", "stl_corrupt", "part.stl", lambda b: b[:96] + struct.pack("<f", math.nan) + b[100:])
    box = case("stl_ascii_cut_short", "file", "fail", {"stl_corrupt"}, shape=good)
    ascii_stl(tri, box / "part.stl")
    (box / "part.stl").write_bytes((box / "part.stl").read_bytes()[:-40])

    box = case("step_face_turned", "undecided", "review", (), {"step_repaired"}, shape=good, tri=tri)
    text = (box / "part.step").read_text()
    face = re.search(r"ADVANCED_FACE\([^;]*,\.([TF])\.\);", text)
    (box / "part.step").write_text(text[:face.start(1)] + "TF"["FT".index(face[1])] + text[face.end(1):])

    # The tilt leaves edges 10 mm off their faces, so OpenCascade finds the part near every probe line.
    box = case("step_bore_tilted_off_its_edges", "wrong part", "fail",
               {"invalid_solid", "hole_missing", "bore_blocked", "hole_depth", "undrawn_feature", "volume"}, shape=good, tri=tri, must_fail=[("step", "valid solid")])
    text = (box / "part.step").read_text()
    place = re.search(r"CYLINDRICAL_SURFACE\(''\s*,(#\d+),9\.\)", text)[1]
    axis = re.search(place + r" = AXIS2_PLACEMENT_3D\(''\s*,#\d+,(#\d+)", text)[1]
    way = re.search(axis + r" = DIRECTION\(''\s*,(\([^)]*\))", text)
    (box / "part.step").write_text(text[:way.start(1)] + "(0.5,0.,-1.)" + text[way.end(1):])

    # What cannot be decided here
    case("step_free_form_surfaces", "undecided", "review", (), {"unsupported_surface", "hole_missing", "corner_radius", "step_repaired"},
         shape=cq.Shape.cast(BRepBuilderAPI_NurbsConvert(good.wrapped, True).Shape()), tri=tri)
    box = case("step_with_loose_edges", "undecided", "review", (), {"loose_tolerance", "step_repaired"}, shape=good, tri=tri)
    text = (box / "part.step").read_text()
    point = re.search(r"VERTEX_POINT\(''\s*,(#\d+)\)", text)[1]
    place = re.search(point + r" = CARTESIAN_POINT\(''\s*,\(([^,]*),", text)
    # One vertex 0.03 mm off the edges that meet there
    (box / "part.step").write_text(text[:place.start(1)] + repr(float(place[1]) + 0.03) + text[place.end(1):])
    box = both("drawing_in_inches", "undecided", "review", (), {"drawing_unsupported"}, part=good)
    replaced(box / "drawing.json", b'"units": "mm"', b'"units": "inch"')
    box = both("drawing_with_unknown_rule", "undecided", "review", (), {"drawing_unsupported"}, part=good)
    replaced(box / "drawing.json", b'"solids": 1', b'"solids": 1, "flatness": 0.05')
    both("time_limit", "undecided", "review", (), {"step_limit", "stl_limit"}, part=good, limits=dict(wall_s=0.05))
    both("memory_limit", "undecided", "review", (), {"step_reader_failed", "stl_reader_failed"}, part=good, limits=dict(memory_bytes=12 * 2**20))
    both("size_limit", "undecided", "review", (), {"step_limit", "stl_limit"}, part=good, limits=dict(file_bytes=1000))

    # A second drawing: square corners, a pocket from below, no symmetry and other sizes
    def block(d=8.0):
        part = cq.Workplane("XY").box(100, 60, 10).val()
        for c in (rod(-30, 12, d, -9, 9), rod(21, -9, 20, -9, -5 + 2.5)):
            part = part.cut(c.val())
        return part.Solids()[0]
    for name, want, fails, d in (("second_drawing_good", "pass", (), 8.0), ("second_drawing_hole_over", "fail", {"hole_diameter"}, 8.06)):
        box = both(name, "second drawing", want, fails, part=block(d), seen={("step", "H diameter"): d, ("stl", "H diameter"): d,
                   ("step", "U least depth"): 2.5, ("stl", "U greatest depth"): 2.5})
        (box / "drawing.json").write_text(json.dumps(SECOND, indent=1))

    # A third drawing: only its corners are large enough for a coarse mesh to miss
    third = cq.Workplane("XY").box(100, 60, 10).edges("|Z").fillet(20).val().cut(rod(5, 3, 4, -9, 9).val()).Solids()[0]
    for name, want, reviews, angle in (("third_drawing_good", "pass", (), 0.05), ("third_drawing_corners_coarse", "review", {"mesh_too_coarse"}, 0.35)):
        box = case(name, "third drawing", want, (), reviews, shape=third, tri=mesh(third, 0.5, angle))
        (box / "drawing.json").write_text(json.dumps(THIRD, indent=1))
    return cases
