"""Sideways load through a roof or floor into its walls, one direction at a time.
`flexible`: simple spans between wall lines. `rigid`: by stiffness, with twist.
Provenance: written here for the om-ple scenario bench, 2026-12-31.
"""
import math

import quantity as qn

KIND = "lateral"


def read(s, get):
    f = dict(length=get(s["length"], "m", "length"), depth=get(s["depth"], "m", "depth"), way=s["behaviour"],
             twist=get(s.get("accidental", 0), "1", "accidental"))
    if f["way"] not in ("flexible", "rigid", "both") or min(f["length"], f["depth"]) <= 0:
        raise qn.Refused("behaviour is flexible, rigid or both, and sizes are above zero")
    f["walls"] = {n: dict(at=get(w["at"], "m", f"wall {n}"), run=get(w["length"], "m", f"wall {n}"),
                          k=get(w["stiffness"], "N/m", f"wall {n}") if "stiffness" in w else None) for n, w in s["walls"].items()}
    f["loads"] = [dict(case=p["case"], w=get(p["w"], "N/m", "w")) for p in s["loads"]]
    if any(w["run"] <= 0 or not 0 <= w["at"] <= f["length"] or (f["way"] != "flexible" and not (w["k"] or 0) > 0) for w in f["walls"].values()):
        raise qn.Refused("a wall is off the diaphragm, has no length, or has no stiffness")
    return f


def drop(s, what):
    kind, _, name = what.partition(".")
    if kind != "wall" or name not in s["walls"]:
        raise qn.Refused(f"nothing called {what} to take away")
    return {**s, "walls": {k: v for k, v in s["walls"].items() if k != name}}


def spans(f, w):
    """Reactions, shears beside each wall and the largest moment, one simple span after another."""
    order = sorted(f["walls"], key=lambda n: f["walls"][n]["at"])
    at = [f["walls"][n]["at"] for n in order]
    if len(set(at)) < 2 or len(set(at)) != len(at):
        return None
    force, beside, bend = dict.fromkeys(order, 0.0), dict.fromkeys(order, 0.0), 0.0
    hang = {0: at[0], len(at) - 1: f["length"] - at[-1]}
    for i, o in hang.items():
        force[order[i]] += w * o
        beside[order[i]] = w * o
        bend = max(bend, w * o * o / 2)
    for i in range(len(at) - 1):
        l = at[i + 1] - at[i]
        # An overhang at an end of the diaphragm bends the span beside it.
        left = w * hang[0]**2 / 2 if i == 0 else 0.0
        right = w * hang[len(at) - 1]**2 / 2 if i == len(at) - 2 else 0.0
        a, b = w * l / 2 + (left - right) / l, w * l / 2 - (left - right) / l
        for n, r in ((order[i], a), (order[i + 1], b)):
            force[n] += r
            beside[n] = max(beside[n], abs(r))
        if 0 < a / w < l:
            bend = max(bend, abs(a * a / w / 2 - left))
    return force, beside, bend


def shared(f, w):
    """By stiffness about the middle of stiffness, the load off its middle by the accidental share either way."""
    walls, total, l = f["walls"], w * f["length"], f["length"]
    k = math.fsum(x["k"] for x in walls.values())
    mid = math.fsum(x["k"] * x["at"] for x in walls.values()) / k
    turn = math.fsum(x["k"] * (x["at"] - mid)**2 for x in walls.values())
    out = []
    for side in (-1, 1) if f["twist"] else (0,):
        arm = l / 2 + side * f["twist"] * l - mid
        if turn <= 1e-12 * k * l * l:
            if abs(arm) > 1e-9 * l:
                return None
            out.append(({n: total * x["k"] / k for n, x in walls.items()}, total, l / 2))
        else:
            out.append(({n: total * x["k"] * (1 / k + arm * (x["at"] - mid) / turn) for n, x in walls.items()}, total, l / 2 + side * f["twist"] * l))
    return out


def along(f, force, w):
    """Shear beside each wall and the moment, walking along the diaphragm under known wall forces."""
    beside, bend, order = {}, 0.0, sorted(f["walls"], key=lambda n: f["walls"][n]["at"])
    for n in order:
        x = f["walls"][n]["at"]
        before = w * x - math.fsum(force[o] for o in order if f["walls"][o]["at"] < x)
        beside[n] = max(abs(before), abs(before - force[n]))
    for i in range(2001):
        x = f["length"] * i / 2000
        bend = max(bend, abs(w * x * x / 2 - math.fsum(force[o] * (x - f["walls"][o]["at"]) for o in order if f["walls"][o]["at"] < x)))
    return beside, bend


def run(f, factor):
    w = abs(math.fsum(factor(p["case"]) * p["w"] for p in f["loads"]))
    v, off, l = {}, 0.0, f["length"]
    if w == 0:
        return dict(values={}, proofs=[], fault=("no_load", "no sideways load in this scenario"), soft=True)

    def keep(force, beside, bend, total, centre):
        nonlocal off
        off = max(off, abs(math.fsum(force.values()) / total - 1),
                  abs(math.fsum(r * f["walls"][n]["at"] for n, r in force.items()) / (total * centre) - 1))
        for n, r in force.items():
            for key, value, u in (("force", abs(r), "N"), ("unit_shear", abs(r) / f["walls"][n]["run"], "N/m"), ("diaphragm_shear", beside[n] / f["depth"], "N/m")):
                old = v.get(f"{n}.{key}", (0.0, u))[0]
                v[f"{n}.{key}"] = (max(old, value), u)
        v["chord"] = (max(v.get("chord", (0.0,))[0], bend / f["depth"]), "N")
    if f["way"] in ("flexible", "both"):
        s = spans(f, w)
        if s is None:
            return dict(values={}, proofs=[], fault=("unstable", "fewer than two wall lines hold the diaphragm"))
        keep(*s, w * l, l / 2)
    if f["way"] in ("rigid", "both"):
        s = shared(f, w)
        if s is None:
            return dict(values={}, proofs=[], fault=("unstable", "nothing in this direction stops the diaphragm from turning"))
        for force, total, centre in s:
            keep(force, *along(f, force, w), total, centre)
    return dict(values=v, proofs=[("walls carry the load and its moment", off, 1e-9)], fault=None)
