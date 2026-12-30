"""Synthetic pump adapter plate in mm. Requires CadQuery 2.7.0.
Provenance: created for the om-ple offline rehearsal. Unrated concept.
"""
from pathlib import Path
import json
import math
import zipfile
import cadquery as cq


def build(pitch=140):
    part = cq.Workplane("XY").box(320, 220, 16).edges("|Z").fillet(16)
    for dx, dy, diameter in [(270, 170, 18), (pitch, 110, 13)]:
        part = part.faces(">Z").workplane().rect(dx, dy, forConstruction=True).vertices().hole(diameter)
    return part.faces(">Z").workplane().hole(80)


def verify(file):
    # Independent drawing coordinates. Equal volume alone misses shifted holes.
    solid = cq.importers.importStep(str(file)).val()
    if not solid.isValid() or len(solid.Solids()) != 1:
        raise ValueError("invalid STEP solid")
    bounds = solid.BoundingBox()
    size = [bounds.xlen, bounds.ylen, bounds.zlen]
    if any(abs(a-b) > .001 for a,b in zip(size, (320,220,16))):
        raise ValueError("envelope")
    volume = (320*220 - (4-math.pi)*16**2 - math.pi*(40**2+4*9**2+4*6.5**2))*16
    if abs(solid.Volume()-volume) > .01:
        raise ValueError("volume")
    holes = {(0,0,40)}
    for sx in (-1,1):
        for sy in (-1,1):
            holes.update([(sx*135,sy*85,9), (sx*70,sy*55,6.5)])
    for z in (-8,8):
        circles = set()
        for edge in solid.Edges():
            if edge.geomType() == "CIRCLE" and edge.IsClosed():
                x,y,h = edge.arcCenter().toTuple()
                if abs(h-z) < .001:
                    circles.add((round(x,3),round(y,3),round(edge.radius(),3)))
        if circles != holes:
            raise ValueError("hole pattern")
    rim = max(edge.BoundingBox().xmax for edge in solid.Edges()
              if edge.geomType() == "CIRCLE" and edge.IsClosed())
    if abs(rim-144) > .001 or abs(bounds.xmax-160) > .001:
        raise ValueError("outer edge clearance")
    return dict(rim_x_mm=round(rim,3), side_x_mm=round(bounds.xmax,3), units="mm", envelope=[round(x,3) for x in size],
                volume_mm3=round(solid.Volume(),3), holes=len(holes),
                mass_kg_at_7850=round(solid.Volume()*7.85e-6,4))


if __name__ == "__main__":
    plate = build()
    cq.exporters.export(plate, "plate.step")
    cq.exporters.export(plate, "plate.stl", tolerance=.01, angularTolerance=.08)
    cq.exporters.export(plate, "plate.svg", opt=dict(width=840,height=560,
                        projectionDir=(1,-1.6,1.4),showHidden=False,strokeWidth=.5))
    result = verify("plate.step")
    cq.exporters.export(build(144), "wrong.step")
    try:
        verify("wrong.step")
    except ValueError as fault:
        if str(fault) != "hole pattern":
            raise
    else:
        raise RuntimeError("shifted holes accepted")
    Path("result.json").write_text(json.dumps(result,indent=2)+"\n")
    with zipfile.ZipFile("design.zip","w",zipfile.ZIP_DEFLATED) as z:
        for name in ("plate.step","plate.stl","plate.svg","result.json","pump_plate.py"):
            z.write(name)
    print(result)
