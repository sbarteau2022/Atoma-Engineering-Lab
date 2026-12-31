"""Heat through a layered wall, and a cooling plant that must carry its load with a unit out.
Provenance: written here for the om-ple scenario bench, 2026-12-31.
"""
import math

import quantity as qn

KIND = "wall"


def read(s, get):
    f = dict(inside=get(s["inside_film"], "W/m^2/K", "inside_film"), outside=get(s["outside_film"], "W/m^2/K", "outside_film"),
             layers=[(get(y["thickness"], "m", "thickness"), get(y["conductivity"], "W/m/K", "conductivity")) for y in s["layers"]],
             loads=[dict(case=p["case"], a=get(p["inside"], "K", "inside"), b=get(p["outside"], "K", "outside")) for p in s["loads"]])
    if min([f["inside"], f["outside"]] + [x for y in f["layers"] for x in y]) <= 0 or min(x for p in f["loads"] for x in (p["a"], p["b"])) < 100:
        raise qn.Refused("wall sizes, or a temperature that is not absolute: give it in degC, degF or K")
    return f


def drop(s, what):
    kind, _, i = what.partition(".")
    if kind != "layer" or not i.isdigit() or not 1 <= int(i) <= len(s["layers"]):
        raise qn.Refused(f"nothing called {what} to take away")
    return {**s, "layers": s["layers"][:int(i) - 1] + s["layers"][int(i):]}


def run(f, factor):
    on = [p for p in f["loads"] if factor(p["case"])]
    if len(on) != 1 or factor(on[0]["case"]) != 1:
        return dict(values={}, proofs=[], fault=("not_covered", "temperatures do not add: one case at a time, factor 1"), soft=True)
    a, b = on[0]["a"], on[0]["b"]
    r = [1 / f["inside"]] + [t / k for t, k in f["layers"]] + [1 / f["outside"]]
    q = (a - b) / sum(r)
    faces, t = [], a
    for x in r:
        t -= q * x
        faces.append(t)
    v = dict(flux=(abs(q), "W/m^2"), transmittance=(1 / sum(r), "W/m^2/K"), inside_face=(faces[0], "K"), outside_face=(faces[-2], "K"))
    v.update({f"face{i}": (x, "K") for i, x in enumerate(faces[:-1])})
    return dict(values=v, proofs=[("heat in is heat out", abs(faces[-1] - b) / max(abs(a - b), 1e-9), 1e-9)], fault=None)


class Plant:
    KIND = "cooling"

    @staticmethod
    def read(s, get):
        f = dict(units={n: get(c, "W", f"unit {n}") for n, c in s["units"].items()}, supply=get(s["supply"], "K", "supply"),
                 carry=get(s["flow"], "m^3/s", "flow") * get(s["density"], "kg/m^3", "density") * get(s["specific_heat"], "J/kg/K", "specific_heat"),
                 loads=[dict(case=p["case"], q=get(p["heat"], "W", "heat")) for p in s["loads"]], flow_by_unit=s.get("flow_by_unit", False))
        f["store"] = get(s["store"], "J/K", "store") if "store" in s else None
        f["ceiling"] = get(s["ceiling"], "K", "ceiling") if "ceiling" in s else None
        if (f["store"] is None) != (f["ceiling"] is None) or type(f["flow_by_unit"]) is not bool:
            raise qn.Refused("a store of heat goes with a ceiling temperature, and flow_by_unit is true or false")
        if not f["units"] or min(f["units"].values()) <= 0 or f["carry"] <= 0 or f["supply"] < 100:
            raise qn.Refused("plant sizes, or a supply temperature that is not absolute")
        f["whole"] = len(f["units"])
        return f

    @staticmethod
    def drop(s, what):
        kind, _, name = what.partition(".")
        if kind != "unit" or name not in s["units"]:
            raise qn.Refused(f"nothing called {what} to take away")
        return {**s, "units": {k: v for k, v in s["units"].items() if k != name}}

    @staticmethod
    def run(f, factor):
        q = math.fsum(factor(p["case"]) * p["q"] for p in f["loads"])
        if q <= 0:
            return dict(values={}, proofs=[], fault=("no_load", "no heat in this scenario"), soft=True)
        v = {}
        if f["store"] is not None:
            # With every unit stopped the store warms at heat / store.
            v["ride_through"] = (f["store"] * (f["ceiling"] - f["supply"]) / q, "s")
        if not f["units"]:
            return dict(values=v, proofs=[], fault=None if f["store"] else ("no_cooling", "no unit is left and there is no store of cold"))
        carry = f["carry"] * (len(f["units"]) / f["whole"] if f["flow_by_unit"] else 1)
        v.update(loading=(q / sum(f["units"].values()), "1"), rise=(q / carry, "K"), leaving=(f["supply"] + q / carry, "K"))
        return dict(values=v, proofs=[("the stream carries the heat", abs(carry * (v["leaving"][0] - f["supply"]) / q - 1), 1e-9)], fault=None)
