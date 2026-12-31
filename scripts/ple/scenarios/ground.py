"""Footings (bearing, sliding, overturning, settlement of clay) and lateral load on a diaphragm and its walls.
Provenance: written here for the om-ple scenario bench, 2026-12-31.
"""
import math

import quantity as qn

KIND = "footing"


def read(s, get):
    f = {k: get(s[k], "m", k) for k in ("width", "length")}
    if min(f.values()) <= 0:
        raise qn.Refused("footing size")
    f["friction"] = get(s["friction"], "1", "friction") if "friction" in s else None
    f["loads"] = [dict(case=p["case"], N=get(p.get("N", 0), "N", "N"), M=get(p.get("M", 0), "N*m", "M"), H=get(p.get("H", 0), "N", "H")) for p in s["loads"]]
    if "clay" in s:
        c = s["clay"]
        if c["spread"] not in ("2:1", "boussinesq"):
            raise qn.Refused("spread is 2:1 or boussinesq")
        f["clay"] = dict(spread=c["spread"], depth=get(c["footing_depth"], "m", "footing_depth"), over=get(c["overburden"], "Pa", "overburden"),
                         layers=[{k: get(y[k], u, k) for k, u in (("thickness", "m"), ("weight", "N/m^3"), ("Cc", "1"), ("Cr", "1"), ("e0", "1"), ("preload", "Pa"))
                                  } | {"clay": bool(y.get("compressible", True))} for y in c["layers"]])
        if any(y["thickness"] <= 0 or min(y["weight"], y["preload"], y["Cc"], y["Cr"], y["e0"]) < 0 for y in f["clay"]["layers"]):
            raise qn.Refused("clay layer sizes")
    return f


def drop(s, what):
    raise qn.Refused(f"a footing has no part {what} to take away")


def corner(q, b, l, z):
    """Boussinesq stress under the middle of a loaded rectangle: four quarters, each at its corner."""
    m, n = b / 2 / z, l / 2 / z
    v = m * m + n * n + 1
    a = math.atan2(2 * m * n * math.sqrt(v), v - m * m * n * n)
    return 4 * q / (4 * math.pi) * (2 * m * n * math.sqrt(v) / (v + m * m * n * n) * (v + 1) / v + a)


def settle(f, q, spread, parts):
    total, z, over = 0.0, 0.0, f["clay"]["over"]
    for y in f["clay"]["layers"]:
        h = y["thickness"] / parts
        for i in range(parts):
            mid = z + (i + 0.5) * h
            s0 = over + y["weight"] * (i + 0.5) * h
            more = corner(q, f["width"], f["length"], mid) if spread == "boussinesq" else \
                q * f["width"] * f["length"] / ((f["width"] + mid) * (f["length"] + mid))
            if y["clay"] and more > 0:
                top, pre = s0 + more, max(y["preload"], s0)
                total += h / (1 + y["e0"]) * (y["Cr"] * math.log10(min(top, pre) / s0) + y["Cc"] * math.log10(max(top, pre) / pre))
        z, over = z + y["thickness"], over + y["weight"] * y["thickness"]
    return total


def run(f, factor):
    n, m, h = (math.fsum(factor(p["case"]) * p[k] for p in f["loads"]) for k in ("N", "M", "H"))
    b, l, m, h = f["width"], f["length"], abs(m), abs(h)
    if n <= 0:
        return dict(values={}, proofs=[], fault=("lifts_off", "no weight holds the footing down"))
    e = m / n
    v = {"eccentricity": (e, "m"), "overturning_margin": (n * l / 2 / m if m else 1e9, "1")}
    if e >= l / 2:
        return dict(values=v, proofs=[], fault=("overturns", "the load falls outside the footing"))
    if e <= l / 6:
        top, low, touch = n / b / l * (1 + 6 * e / l), n / b / l * (1 - 6 * e / l), l
    else:
        touch = 3 * (l / 2 - e)
        top, low = 2 * n / b / touch, 0.0
    v.update(pressure=(top, "Pa"), least_pressure=(low, "Pa"), contact=(touch / l, "1"), mean_pressure=(n / b / l, "Pa"))
    if f["friction"] is not None:
        v["sliding"] = (h / (f["friction"] * n), "1")
    elif h:
        return dict(values=v, proofs=[], fault=("not_covered", "a sideways load and no friction given"), soft=True)
    # The pressure under strips must carry the load back.
    strips, up, arm = 4000, 0.0, 0.0
    for i in range(strips):
        x = (i + 0.5) * l / strips
        p = max(top - (top - low) * x / touch, 0.0) if x < touch else 0.0
        up += p * b * l / strips
        arm += p * b * l / strips * (l / 2 - x)
    proofs = [("pressure carries the load", abs(up / n - 1), 1e-3), ("pressure carries the moment", abs(arm - m) / (n * l), 1e-3)]
    other = {}
    if "clay" in f:
        q = n / b / l
        kind = f["clay"]["spread"]
        s = settle(f, q, kind, 40)
        v["settlement"] = (s, "m")
        other["settlement"] = settle(f, q, "2:1" if kind == "boussinesq" else "boussinesq", 40)
        proofs.append(("settlement holds with thinner slices", abs(settle(f, q, kind, 160) - s) / (s or 1), 1e-2))
    return dict(values=v, proofs=proofs, fault=None, other=other)
