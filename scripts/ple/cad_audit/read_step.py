"""Measure a STEP file with OpenCascade. Run by run.py in a limited process.
It is given no drawing, so it cannot measure what the drawing hopes for.
Lengths are mm: OpenCascade converts from the unit the file declares.
Provenance: written here for the om-ple CAD acceptance workstream, 2026-12-31.
"""
import json
import math
import sys

NEAR = 1e-4  # mm, two places taken as one


class Corrupt(ValueError):
    pass


def framed(path):
    """Refuse a file that is not whole before OpenCascade, which refuses it too, sees it."""
    with open(path, "rb") as f:
        data = f.read()
    if not data.lstrip().startswith(b"ISO-10303-21;"):
        raise Corrupt("no ISO-10303-21 header")
    if not data.rstrip().endswith(b"END-ISO-10303-21;"):
        raise Corrupt("the file ends before END-ISO-10303-21")


def load(path):
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.Interface import Interface_Static
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TColStd import TColStd_SequenceOfAsciiString
    reader = STEPControl_Reader()
    Interface_Static.SetCVal_s("xstep.cascade.unit", "MM")
    if reader.ReadFile(path) != IFSelect_RetDone:
        raise Corrupt("OpenCascade cannot read the file")
    faults = reader.WS().ModelCheckList(True)
    bad = []
    faults.Start()
    while faults.More():
        if faults.Value().NbFails():
            bad.append(faults.Value().CFail(1))
        faults.Next()
    if bad:
        raise Corrupt(f"{len(bad)} entities are broken, first: {bad[0][:160]}")
    names = [TColStd_SequenceOfAsciiString() for _ in range(3)]
    reader.FileUnits(*names)
    units = sorted({names[0].Value(i).ToCString().lower() for i in range(1, names[0].Length() + 1)})
    roots, moved = reader.NbRootsForTransfer(), reader.TransferRoots()
    if roots < 1 or moved < 1:
        raise Corrupt("the file holds no shape")
    # OpenCascade mends what it can while reading and says so only here.
    told, notes = reader.WS().TransferReader().LastCheckList(), set()
    told.Start()
    while told.More():
        v = told.Value()
        notes.update(v.CWarning(i) for i in range(1, v.NbWarnings() + 1))
        notes.update(v.CFail(i) for i in range(1, v.NbFails() + 1))
        told.Next()
    shape = reader.OneShape()
    if shape is None or shape.IsNull():
        raise Corrupt("the file holds no shape")
    return shape, units, roots, moved, sorted(notes)[:20]


def explore(shape, kind, avoid=None):
    from OCP.TopExp import TopExp_Explorer
    walk = TopExp_Explorer(shape, kind) if avoid is None else TopExp_Explorer(shape, kind, avoid)
    while walk.More():
        yield walk.Current()
        walk.Next()


def surface(face):
    """Type, outward normal and a point at the middle of a face, and its area."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepGProp import BRepGProp, BRepGProp_Face
    from OCP.GProp import GProp_GProps
    from OCP.gp import gp_Pnt, gp_Vec
    s = BRepAdaptor_Surface(face)
    p, n = gp_Pnt(), gp_Vec()
    BRepGProp_Face(face).Normal((s.FirstUParameter() + s.LastUParameter()) / 2,
                                (s.FirstVParameter() + s.LastVParameter()) / 2, p, n)
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    n.Normalize()
    return s, (p.X(), p.Y(), p.Z()), (n.X(), n.Y(), n.Z()), abs(props.Mass())


def zspan(face):
    from OCP.BRepBndLib import BRepBndLib
    from OCP.Bnd import Bnd_Box
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(face, box, False, False)
    b = box.Get()
    return b[2], b[5]


def sort_faces(faces):
    """Upright round walls, by axis, radius and side, and every other face."""
    from OCP.GeomAbs import GeomAbs_SurfaceType as T
    named = {T.GeomAbs_Plane: "plane", T.GeomAbs_Cylinder: "cylinder", T.GeomAbs_Cone: "cone",
             T.GeomAbs_Sphere: "sphere", T.GeomAbs_Torus: "torus"}
    walls, planes, other, unsupported = [], [], [], []
    for face in faces:
        s, p, n, area = surface(face)
        name = named.get(s.GetType())
        if name is None:
            unsupported.append(str(s.GetType()).split(".")[-1].replace("GeomAbs_", ""))
        elif name == "plane":
            planes.append((p, n, area))
        elif name == "cylinder" and abs(s.Cylinder().Axis().Direction().Z()) > 1 - 1e-12:
            c = s.Cylinder()
            x, y = c.Axis().Location().X(), c.Axis().Location().Y()
            inward = n[0] * (p[0] - x) + n[1] * (p[1] - y) < 0
            lo, hi = zspan(face)
            for w in walls:
                if w["inward"] == inward and math.hypot(w["x"] - x, w["y"] - y) < NEAR and abs(w["r"] - c.Radius()) < NEAR:
                    break
            else:
                w = dict(x=x, y=y, r=c.Radius(), inward=inward, spans=[], area=0.0)
                walls.append(w)
            w["spans"].append((lo, hi))
            w["area"] += area
        else:
            other.append(f"{name} near ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}), area {area:.3f} mm2")
    return walls, planes, other, unsupported


def runs(spans):
    """Join touching height spans. Two runs on one axis are two openings."""
    out = []
    for lo, hi in sorted(spans):
        if out and lo <= out[-1][1] + NEAR:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return out


def probe(shape, x, y, r):
    """Heights at which upright lines through an opening meet the part."""
    from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
    from OCP.gp import gp_Dir, gp_Lin, gp_Pnt
    cut = IntCurvesFace_ShapeIntersector()
    cut.Load(shape, 1e-7)
    lines = []
    for i in range(-1, 12):
        a, d = (0.0, 0.0) if i < 0 else (2 * math.pi * (i + 0.37) / 12, 0.95 * r)
        cut.Perform(gp_Lin(gp_Pnt(x + d * math.cos(a), y + d * math.sin(a), 0), gp_Dir(0, 0, 1)), -1e6, 1e6)
        if not cut.IsDone():
            raise RuntimeError("a probe line gave no answer")
        lines.append(sorted(cut.WParameter(k) for k in range(1, cut.NbPnt() + 1)))
    return lines


def measure(path):
    framed(path)
    shape, units, roots, moved, notes = load(path)
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.Bnd import Bnd_Box
    from OCP.GProp import GProp_GProps
    from OCP.ShapeAnalysis import ShapeAnalysis_ShapeTolerance
    from OCP.TopAbs import TopAbs_ShapeEnum as K
    from OCP.TopoDS import TopoDS
    solids = list(explore(shape, K.TopAbs_SOLID))
    loose = sum(1 for kind, avoid in ((K.TopAbs_SHELL, K.TopAbs_SOLID), (K.TopAbs_FACE, K.TopAbs_SHELL),
                                      (K.TopAbs_EDGE, K.TopAbs_FACE), (K.TopAbs_VERTEX, K.TopAbs_EDGE))
                for _ in explore(shape, kind, avoid))
    out = dict(file_units=units, roots=roots, roots_read=moved, reader_notes=notes, bodies=len(solids), loose=loose,
               valid=BRepCheck_Analyzer(shape).IsValid(),
               brep_tolerance=ShapeAnalysis_ShapeTolerance().Tolerance(shape, 1))
    if not solids:
        return out
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    b = box.Get()
    lo, hi = list(b[:3]), list(b[3:])
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    out.update(box=[lo, hi], volume=props.Mass())
    faces = [TopoDS.Face_s(f) for f in explore(shape, K.TopAbs_FACE)]
    walls, planes, other, unsupported = sort_faces(faces)
    holes, corners, floors = [], [], []
    for w in walls:
        spans = runs(w["spans"])
        if not w["inward"]:
            sx, sy = (1 if w["x"] > (lo[0] + hi[0]) / 2 else -1), (1 if w["y"] > (lo[1] + hi[1]) / 2 else -1)
            tangent = max(abs((hi[0] if sx > 0 else lo[0]) - w["x"] - sx * w["r"]),
                          abs((hi[1] if sy > 0 else lo[1]) - w["y"] - sy * w["r"]))
            quarter = math.pi / 2 * w["r"] * (hi[2] - lo[2])
            if tangent < NEAR and abs(w["area"] - quarter) < 1e-6 * quarter + 1e-3:
                corners.append(dict(at=[sx, sy], radius=w["r"]))
            else:
                other.append(f"outward round wall at ({w['x']:.3f}, {w['y']:.3f}), radius {w['r']:.4f}")
            continue
        whole = 2 * math.pi * w["r"] * sum(h - l for l, h in spans)
        lines = probe(shape, w["x"], w["y"], w["r"])
        for l, h in spans:
            holes.append(dict(centre=[w["x"], w["y"]], diameter=2 * w["r"], z=[l, h],
                              round_share=w["area"] / whole if whole else 0.0, probe=lines))
            floors += [(z, up) for z, up, end in ((l, 1, lo[2]), (h, -1, hi[2])) if abs(z - end) > NEAR]
    for p, n, area in planes:
        axis = max(range(3), key=lambda i: abs(n[i]))
        up = 1 if n[axis] > 0 else -1
        flat = abs(n[axis]) > 1 - 1e-12
        if flat and abs(p[axis] - (hi if up > 0 else lo)[axis]) < NEAR:
            continue
        if flat and axis == 2 and any(abs(p[2] - z) < NEAR and up == side for z, side in floors):
            continue
        other.append(f"plane near ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}), area {area:.3f} mm2")
    out.update(holes=holes, corners=corners, unexplained=other, unsupported=unsupported, faces=len(faces))
    return out


def main(path, out):
    try:
        answer = dict(ok=True, measured=measure(path))
    except Corrupt as fault:
        answer = dict(ok=False, code="corrupt", message=str(fault))
    except ImportError as fault:
        answer = dict(ok=False, code="dependency", message=str(fault))
    except MemoryError:
        answer = dict(ok=False, code="limit", message="out of memory")
    with open(out, "w") as f:
        json.dump(answer, f, allow_nan=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
