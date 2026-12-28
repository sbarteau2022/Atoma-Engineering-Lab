"""Compares om_read's IFC reading with IfcOpenShell's, by hand, on files given.

Provenance: written in this repository (PLE readers, 2026-12-28). IfcOpenShell
(LGPL) is a second opinion here only; nothing that ships uses it.

    pip install ifcopenshell numpy
    PYTHONPATH=. python tests/compare_ifc.py FILE.ifc...
"""

import re
import sys

import ifcopenshell
import ifcopenshell.geom
import ifcopenshell.util.element
import ifcopenshell.util.placement
import ifcopenshell.util.unit
import numpy as np

from om_read import read

EXTRUDED = re.compile(r"extruded [\d.e-]+ from \(([^)]*)\) to \(([^)]*)\)")
OTHER_SHAPE = re.compile(r"; \d+ IFC[A-Z]+(;|$)")


def numbers(text):
    return np.array([float(x) for x in text.split(",")])


def ends(shapes, element, text, scale):
    """True or False: the ends of its extrusions are the shape's. None: not
    comparable (another shape too, a cut, or extrusions in two directions)."""
    parts = EXTRUDED.findall(text)
    if not parts or "cut by" in text or OTHER_SHAPE.search(text):
        return None
    lows = np.array([numbers(a) for a, _ in parts])
    highs = np.array([numbers(b) for _, b in parts])
    way = highs[0] - lows[0]
    if any(np.linalg.norm(np.cross(b - a, way)) > 1e-6 * way @ way for a, b in zip(lows, highs)):
        return None
    try:
        shape = ifcopenshell.geom.create_shape(shapes, element)
    except RuntimeError:
        return None
    way /= np.linalg.norm(way)
    made = np.array(shape.geometry.verts).reshape(-1, 3) / scale @ way
    ours = np.concatenate([lows @ way, highs @ way])
    return bool(abs(made.min() - ours.min()) < 2e-4 and abs(made.max() - ours.max()) < 2e-4)


def compare(path):
    model = ifcopenshell.open(path)
    reading = read(path)
    said = {line["place"]["id"]: line["text"] for line in reading.lines if "id" in line["place"]}
    shapes = ifcopenshell.geom.settings()
    shapes.set("use-world-coords", True)
    shapes.set("disable-opening-subtractions", True)
    scale = ifcopenshell.util.unit.calculate_unit_scale(model)
    products = model.by_type("IfcProduct")
    missing, placed, moved, props, lost, same, differ = 0, 0, 0, 0, 0, 0, []
    for product in products:
        text = said.get(f"#{product.id()}")
        if text is None:
            missing += 1
            continue
        if product.ObjectPlacement and product.ObjectPlacement.is_a("IfcLocalPlacement"):
            placed += 1
            at = re.search(r"; at \(([^)]*)\)", text)
            matrix = ifcopenshell.util.placement.get_local_placement(product.ObjectPlacement)
            moved += at is None or abs(numbers(at[1]) - matrix[:3, 3]).max() > 1e-5
        for pset, values in ifcopenshell.util.element.get_psets(product).items():
            for name in values.keys() - {"id"}:
                props += 1
                lost += f"{' '.join(pset.split())}.{' '.join(name.split())}=" not in text
        agrees = ends(shapes, product, text, scale)
        if agrees is False:
            differ.append(product.id())
        same += agrees is True
    print(
        f"{path}: {len(products)} products, {missing} missing; {placed} placements,"
        f" {moved} differ; {props} property names, {lost} missing;"
        f" extrusion ends agree on {same}, differ on {differ}; unread {len(reading.unread)}"
    )


for name in sys.argv[1:]:
    compare(name)
