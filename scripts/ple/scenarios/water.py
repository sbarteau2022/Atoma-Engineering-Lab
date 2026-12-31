"""Flow in a full pipe, and a basin that fills in a storm and empties through its outlets.
Provenance: written here for the om-ple scenario bench, 2026-12-31.
"""
import math

import quantity as qn

KIND = "pipe"


def read(s, get):
    f = {k: get(s[k], u, k) for k, u in (("diameter", "m"), ("length", "m"), ("roughness", "m"), ("density", "kg/m^3"), ("viscosity", "Pa*s"), ("gravity", "m/s^2"))}
    f["fittings"] = get(s.get("fittings", 0), "1", "fittings")
    f["rise"] = get(s.get("rise", 0), "m", "rise")
    f["loads"] = [dict(case=p["case"], flow=get(p["flow"], "m^3/s", "flow")) for p in s["loads"]]
    if min(f[k] for k in ("diameter", "length", "density", "viscosity", "gravity")) <= 0 or not 0 <= f["roughness"] < 0.05 * f["diameter"]:
        raise qn.Refused("pipe sizes, or a roughness over 5 % of the bore")
    return f


def drop(s, what):
    raise qn.Refused(f"a pipe has no part {what} to take away")


def run(f, factor):
    flow = abs(math.fsum(factor(p["case"]) * p["flow"] for p in f["loads"]))
    d, r = f["diameter"], f["roughness"] / f["diameter"]
    speed = flow / (math.pi * d * d / 4)
    re = f["density"] * speed * d / f["viscosity"]
    if flow == 0:
        return dict(values={}, proofs=[], fault=("no_load", "no flow in this scenario"), soft=True)
    if re < 2300:
        lam, proofs = 64 / re, []
    else:
        # Colebrook and White, 1 / sqrt(lam) found by halving.
        lo, hi = 1.0, 40.0
        miss = lambda x: x + 2 * math.log10(r / 3.7 + 2.51 * x / re)  # noqa: E731
        for _ in range(200):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if miss(mid) < 0 else (lo, mid)
        lam = 1 / lo**2
        near = 0.25 / math.log10(r / 3.7 + 5.74 / re**0.9)**2  # Swamee and Jain
        proofs = [("friction agrees with a second formula", abs(near / lam - 1), 0.04)]
    head = (lam * f["length"] / d + f["fittings"]) * speed**2 / 2 / f["gravity"]
    v = dict(velocity=(speed, "m/s"), reynolds=(re, "1"), friction=(lam, "1"), head_loss=(head, "m"),
             pressure_drop=(f["density"] * f["gravity"] * head, "Pa"), lift=(head + f["rise"], "m"),
             power=(f["density"] * f["gravity"] * flow * max(head + f["rise"], 0), "W"))
    fault = ("between_flows", "Reynolds number 2300 to 4000: neither smooth nor turbulent") if 2300 <= re < 4000 else None
    return dict(values=v, proofs=proofs, fault=fault, soft=bool(fault))


class Basin:
    KIND = "basin"

    @staticmethod
    def read(s, get):
        f = dict(area=[(get(a, "m", "level"), get(b, "m^2", "area")) for a, b in s["area"]], start=get(s["start_level"], "m", "start_level"),
                 top=get(s["top_level"], "m", "top_level"), g=get(s["gravity"], "m/s^2", "gravity"), outlets={}, loads=[])
        for n, o in s["outlets"].items():
            if o["kind"] == "weir":  # Q = c L h^1.5, c in m^0.5/s
                c = get(o["c"], None, "c")
                f["outlets"][n] = dict(kind="weir", c=c, l=get(o["length"], "m", "length"), z=get(o["level"], "m", "level"))
            elif o["kind"] == "orifice":  # Q = c A sqrt(2 g h) to its middle
                f["outlets"][n] = dict(kind="orifice", c=get(o["c"], "1", "c"), a=get(o["area"], "m^2", "area"), z=get(o["level"], "m", "level"))
            else:
                raise qn.Refused(f"outlet {n}")
        for p in s["loads"]:
            table = [(get(t, "s", "time"), get(q, "m^3/s", "inflow")) for t, q in p["inflow"]]
            if len(table) < 2 or any(b[0] <= a[0] for a, b in zip(table, table[1:])) or min(q for _, q in table) < 0:
                raise qn.Refused("inflow is a table of rising times")
            f["loads"].append(dict(case=p["case"], table=table))
        z = [a for a, _ in f["area"]]
        if not z or z != sorted(set(z)) or min(b for _, b in f["area"]) <= 0 or not z[0] <= f["start"] <= f["top"] or f["top"] > z[-1] + 1e-9 or not f["loads"]:
            raise qn.Refused("the area table must rise and reach from the start to the top level")
        return f

    @staticmethod
    def drop(s, what):
        kind, _, name = what.partition(".")
        if kind != "outlet" or name not in s["outlets"]:
            raise qn.Refused(f"nothing called {what} to take away")
        return {**s, "outlets": {k: v for k, v in s["outlets"].items() if k != name}}

    @staticmethod
    def at(table, x):
        if x <= table[0][0]:
            return table[0][1]
        for (a, p), (b, q) in zip(table, table[1:]):
            if x <= b:
                return p + (q - p) * (x - a) / (b - a)
        return table[-1][1]

    @classmethod
    def out(cls, f, z):
        total = 0.0
        for o in f["outlets"].values():
            h = z - o["z"]
            if h > 0:
                total += o["c"] * o["l"] * h**1.5 if o["kind"] == "weir" else o["c"] * o["a"] * math.sqrt(2 * f["g"] * h)
        return total

    @classmethod
    def fill(cls, f, factor, steps):
        """Level, by fourth-order steps, with the water in and out counted beside it."""
        end = max(p["table"][-1][0] for p in f["loads"])
        inflow = lambda t: math.fsum(factor(p["case"]) * cls.at(p["table"], t) if p["table"][0][0] <= t <= p["table"][-1][0] else 0.0 for p in f["loads"])  # noqa: E731
        rise = lambda t, z: (inflow(t) - cls.out(f, z)) / cls.at(f["area"], z)  # noqa: E731
        z, h, high, peak, came, went = f["start"], end / steps, f["start"], 0.0, 0.0, 0.0
        for i in range(steps):
            t = i * h
            a = rise(t, z)
            b = rise(t + h / 2, z + h / 2 * a)
            c = rise(t + h / 2, z + h / 2 * b)
            d = rise(t + h, z + h * c)
            new = max(z + h / 6 * (a + 2 * b + 2 * c + d), f["area"][0][0])
            came += h / 6 * (inflow(t) + 4 * inflow(t + h / 2) + inflow(t + h))
            went += h / 6 * (cls.out(f, z) + 4 * cls.out(f, (z + new) / 2) + cls.out(f, new))
            z = new
            high, peak = max(high, z), max(peak, cls.out(f, z))
        return z, high, peak, came, went

    @classmethod
    def held(cls, f, z):
        """Water below a level, the area running straight between the levels of its table."""
        total, table = 0.0, f["area"]
        if len(table) == 1:
            return table[0][1] * (z - table[0][0])
        for (a, p), (b, q) in zip(table, table[1:]):
            if z > a:
                y = min(z, b)
                total += (y - a) * (p + p + (q - p) * (y - a) / (b - a)) / 2
        return total + max(z - table[-1][0], 0.0) * table[-1][1]

    @classmethod
    def run(cls, f, factor):
        z, high, peak, came, went = cls.fill(f, factor, 3000)
        _, finer, _, _, _ = cls.fill(f, factor, 6000)
        kept = cls.held(f, z) - cls.held(f, f["start"])
        depth = max(high - f["area"][0][0], 1e-9)
        v = dict(highest_level=(high, "m"), freeboard=(f["top"] - high, "m"), peak_outflow=(peak, "m^3/s"), end_level=(z, "m"), inflow_volume=(came, "m^3"))
        proofs = [("water in is water out and kept", abs(came - went - kept) / max(came, 1e-12), 5e-3), ("level holds with shorter steps", abs(high - finer) / depth, 1e-3)]
        return dict(values=v, proofs=proofs, fault=("overtops", "the water passes the top level") if high > f["top"] else None)
