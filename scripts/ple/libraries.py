"""Report host versions and the entry's pinned libraries separately.
Provenance: written here for om-ple, 2026-12-30.
"""
import importlib.metadata as metadata
import json
from pathlib import Path
import re
import shutil
import sys


def audit():
    readers = Path(__file__).resolve().parents[2] / "crates/om-ple/readers"
    lock = (readers / "requirements.txt").read_text()
    pins = dict(re.findall(r"^([\w.-]+)==([^\s]+)", lock, re.M))
    if not pins:
        raise ValueError("empty reader lock")
    optional = "cadquery cadquery-ocp vtk build123d trimesh ifcopenshell openpyxl".split()
    host = {}
    for name in sorted(set(pins) | set(optional)):
        try:
            host[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            host[name] = None
    return dict(python=sys.version.split()[0], host=host, reader_lock=pins,
                different_or_missing=[k for k,v in pins.items() if host[k] != v],
                optional_missing=[k for k in optional if not host[k]],
                executables={k: bool(shutil.which(k)) for k in
                             ("freecad","openscad","blender","gmsh","docker","harbor","cargo")},
                scope="Host distribution and executable inventory only. Task containers can differ.")


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
