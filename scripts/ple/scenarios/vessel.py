"""Pressure in a cylinder or sphere: stress through the wall (Lame) and collapse from outside.
Provenance: written here for the om-ple scenario bench, 2026-12-31.
"""
import math

import quantity as qn

KIND = "vessel"


def read(s, get):
    f = {k: get(s[k], u, k) for k, u in (("inside_radius", "m"), ("wall", "m"), ("E", "Pa"), ("poisson", "1"))}
    f["loss"] = get(s.get("corrosion", 0), "m", "corrosion")
    f["shape"], f["ends"] = s["shape"], s.get("ends", "closed")
    f["loads"] = [dict(case=p["case"], inside=get(p.get("inside", 0), "Pa", "inside"), outside=get(p.get("outside", 0), "Pa", "outside")) for p in s["loads"]]
    if f["shape"] not in ("cylinder", "sphere") or f["ends"] not in ("closed", "open") or min(f["inside_radius"], f["wall"], f["E"]) <= 0 \
            or not 0 <= f["loss"] < f["wall"] or not 0 <= f["poisson"] < 0.5:
        raise qn.Refused("vessel shape, ends or sizes")
    return f


def drop(s, what):
    raise qn.Refused(f"a vessel has no part {what} to take away")


def run(f, factor):
    pi, po = (math.fsum(factor(p["case"]) * p[k] for p in f["loads"]) for k in ("inside", "outside"))
    if pi < 0 or po < 0:
        return dict(values={}, proofs=[], fault=("not_covered", "a pressure under zero: give absolute pressures or move vacuum outside"), soft=True)
    a, b = f["inside_radius"] + f["loss"], f["inside_radius"] + f["wall"]
    ball = f["shape"] == "sphere"
    n = 3 if ball else 2
    c = (pi * a**n - po * b**n) / (b**n - a**n)
    d = (pi - po) * a**n * b**n / (b**n - a**n)
    radial = lambda r: c - d / r**n                                       # noqa: E731
    hoop = lambda r: c + d / r**n / (2 if ball else 1)                    # noqa: E731
    axial = None if ball else (c if f["ends"] == "closed" else 0.0)
    worst = big = 0.0
    for i in range(201):
        r = a + (b - a) * i / 200
        x, y = radial(r), hoop(r)
        z = y if ball else axial
        worst = max(worst, math.sqrt(((x - y)**2 + (y - z)**2 + (z - x)**2) / 2))
        big = max(big, abs(y))
    v = dict(hoop=(big, "Pa"), von_mises=(worst, "Pa"))
    # Cut the vessel in half: the wall must hold what the pressure pushes. Simpson, 400 slices.
    h = (b - a) / 400
    cut = math.fsum((1 if i in (0, 400) else 4 if i % 2 else 2) * hoop(a + i * h) * ((a + i * h) if ball else 1.0) for i in range(401)) * h / 3
    want = (pi * a * a - po * b * b) / 2 if ball else pi * a - po * b
    scale = max(pi * a**(n - 1), po * b**(n - 1), 1e-12)
    proofs = [("half the vessel balances", abs(cut - want) / scale, 1e-6),
              ("wall meets the pressure on both faces", max(abs(radial(a) + pi), abs(radial(b) + po)) / max(pi, po, 1e-12), 1e-9)]
    t, mean = b - a, (a + b) / 2
    fault = None
    if po > pi:
        if ball:
            # Classical value for a perfect shell; real ones buckle far below it, so it only refuses.
            limit = 2 * f["E"] * (t / mean)**2 / math.sqrt(3 * (1 - f["poisson"]**2))
            fault = ("not_covered", "a sphere under outside pressure buckles below theory by an amount this bench does not know")
        else:
            limit = f["E"] / (4 * (1 - f["poisson"]**2)) * (t / mean)**3  # long tube, no stiffeners
        v["collapse"] = ((po - pi) / limit, "1")
    return dict(values=v, proofs=proofs, fault=fault, soft=bool(fault))
