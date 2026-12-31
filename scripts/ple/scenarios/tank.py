"""An upright open tank of liquid: hoop stress in each ring of plates, and what holds it down when it is empty.
Provenance: written here for the om-ple scenario bench, 2026-12-31.
"""
import math

import quantity as qn

KIND = "tank"
FOOT = 0.3048


def read(s, get):
    f = {k: get(s[k], u, k) for k, u in (("radius", "m"), ("height", "m"), ("gravity", "m/s^2"))}
    f["loss"] = get(s.get("corrosion", 0), "m", "corrosion")
    f["weight"] = get(s["empty_weight"], "N", "empty_weight") if "empty_weight" in s else None
    f["rings"] = sorted(((n, get(r["bottom"], "m", f"ring {n}"), get(r["wall"], "m", f"ring {n}")) for n, r in s["rings"].items()), key=lambda r: r[1])
    f["loads"] = [dict(case=p["case"], level=get(p.get("level", 0), "m", "level"), density=get(p.get("density", 0), "kg/m^3", "density"),
                       turn=get(p.get("overturning", 0), "N*m", "overturning")) for p in s["loads"]]
    if min(f["radius"], f["height"], f["gravity"]) <= 0 or f["rings"][0][1] != 0 or min(r[2] for r in f["rings"]) <= f["loss"] or f["loss"] < 0 \
            or f["rings"][-1][1] >= f["height"] or len({r[1] for r in f["rings"]}) != len(f["rings"]) or max(r[2] for r in f["rings"]) > f["radius"] / 20:
        raise qn.Refused("tank sizes: the lowest ring starts at 0, walls outlast the corrosion and are thin beside the radius")
    return f


def drop(s, what):
    raise qn.Refused(f"a tank has no part {what} to take away")


def run(f, factor):
    parts = [(factor(p["case"]) * p["density"] * f["gravity"], p["level"]) for p in f["loads"]]
    if any(z > f["height"] for g, z in parts if g):
        return dict(values={}, proofs=[], fault=("overtops", "the liquid stands over the top of the tank"))
    push = lambda z: math.fsum(g * max(l - z, 0.0) for g, l in parts)  # noqa: E731
    v, held, top = {}, 0.0, [r[1] for r in f["rings"][1:]] + [f["height"]]
    for (n, z, wall), end in zip(f["rings"], top):
        t = wall - f["loss"]
        v[f"{n}.hoop"] = (push(z) * f["radius"] / t, "Pa")
        v[f"{n}.hoop_one_foot"] = (push(z + FOOT) * f["radius"] / t, "Pa")
        step = (end - z) / 2000
        held += math.fsum(push(z + (i + 0.5) * step) * f["radius"] / t * t * step for i in range(2000))
    want = math.fsum(g * l * l / 2 for g, l in parts) * f["radius"]
    v["bottom_pressure"] = (push(0.0), "Pa")
    turn = math.fsum(factor(p["case"]) * p["turn"] for p in f["loads"])
    fault = None
    if turn:
        if f["weight"] is None:
            fault = ("not_covered", "a tank pushed over needs its empty weight")
        else:
            v["overturning"] = (abs(turn) / (f["weight"] * f["radius"]), "1")  # about its toe, liquid not counted
    return dict(values=v, proofs=[("rings hold the liquid", abs(held - want) / max(abs(want), 1e-9), 1e-5)], fault=fault, soft=bool(fault))
