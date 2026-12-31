"""A feeder: current, voltage drop, loading after derating, losses and the fault current at its end.
The ampacity, the derating factors and the cable's resistance are givens: no code table is held here.
Provenance: written here for the om-ple scenario bench, 2026-12-31.
"""
import math

import quantity as qn

KIND = "feeder"


def read(s, get):
    f = {k: get(s[k], u, k) for k, u in (("voltage", "V"), ("length", "m"), ("resistance", "ohm/m"), ("reactance", "ohm/m"), ("power_factor", "1"), ("ampacity", "A"))}
    f["phases"], f["sets"] = s["phases"], s["sets"]
    f["derate"] = [get(x, "1", "derate") for x in s["derate"]]
    f["breaker"] = get(s["breaker"], "A", "breaker") if "breaker" in s else None
    f["source_fault"] = get(s["source_fault"], "A", "source_fault") if "source_fault" in s else None
    f["loads"] = []
    for p in s["loads"]:
        if ("current" in p) == ("power" in p):
            raise qn.Refused("a feeder's load is a current or a power")
        i = get(p["current"], "A", "current") if "current" in p else \
            get(p["power"], "W", "power") / (math.sqrt(3) if f["phases"] == 3 else 1) / f["voltage"] / f["power_factor"]
        f["loads"].append(dict(case=p["case"], i=i))
    if f["phases"] not in (1, 3) or type(f["sets"]) is not int or not 1 <= f["sets"] <= 50 or not 0 < f["power_factor"] <= 1 \
            or min(f[k] for k in ("voltage", "length", "resistance", "ampacity")) <= 0 or f["reactance"] < 0 or min(f["breaker"] or 1, f["source_fault"] or 1) <= 0 or any(not 0 < x <= 1 for x in f["derate"]):
        raise qn.Refused("feeder: phases 1 or 3, sets 1 to 50, power factor and derating over 0 and at most 1, sizes above zero")
    return f


def drop(s, what):
    if what != "set.one":
        raise qn.Refused("a feeder can lose set.one")
    if s["sets"] == 1:
        raise qn.Refused("the only set of a feeder is taken away: nothing is left to work")
    return {**s, "sets": s["sets"] - 1}


def run(f, factor):
    i = math.fsum(factor(p["case"]) * p["i"] for p in f["loads"])
    if i <= 0:
        return dict(values={}, proofs=[], fault=("no_load", "no current in this scenario"), soft=True)
    ways, n = (math.sqrt(3) if f["phases"] == 3 else 2.0), f["sets"]
    r, x = f["resistance"] * f["length"] / n, f["reactance"] * f["length"] / n
    c, s = f["power_factor"], math.sqrt(1 - f["power_factor"]**2)
    near = ways * i * (r * c + x * s) / f["voltage"]
    # The whole triangle: the sending voltage is known, the end's is found by halving.
    turn = 1 if f["phases"] == 3 else 2
    send = f["voltage"] / (math.sqrt(3) if f["phases"] == 3 else 1)
    size = lambda v: math.hypot(v * c + turn * i * r, v * s + turn * i * x)  # noqa: E731
    lo, hi = 0.0, send
    if size(send / 2) > send:
        return dict(values={"voltage_drop": (near, "1")}, proofs=[], fault=("voltage_collapses", "over half the voltage is lost on the way"))
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if size(mid) < send else (lo, mid)
    whole = 1 - lo / send
    carry = f["ampacity"] * n * math.prod(f["derate"])
    v = dict(current=(i, "A"), voltage_drop=(near, "1"), end_voltage=(f["voltage"] * (1 - near), "V"), allowed_current=(carry, "A"), loading=(i / carry, "1"),
             losses=((3 if f["phases"] == 3 else 2) * i * i * r, "W"))
    if f["breaker"]:
        v["breaker_over_cable"], v["load_over_breaker"] = (f["breaker"] / carry, "1"), (i / f["breaker"], "1")
    if f["source_fault"]:
        # Source taken as pure reactance; the cable's own resistance and reactance added, bolted three-phase or line to line.
        v["end_fault"] = (send / math.hypot(turn * r, turn * x + send / f["source_fault"]), "A")
    return dict(values=v, proofs=[("voltage triangle closes", abs(size(lo) / send - 1), 1e-9)], fault=None, other=dict(voltage_drop=whole))
