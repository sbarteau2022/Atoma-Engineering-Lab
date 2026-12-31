"""Plane frames, beams and trusses, by the stiffness method (Euler-Bernoulli, small movement).

The answer is not trusted for having been solved. It is proved: every joint must
balance, and every member, bent by the moments that statics gives it, must end
where its joints are. A linear structure has one state that does both.
Provenance: written here for the om-ple scenario bench, 2026-12-31.
"""
import math

import quantity as qn

KIND = "frame"
MOST = 180  # unknowns
G = "m"


def solve(a, b):
    """Gauss with row pivots. None where the matrix has no answer worth having."""
    n = len(b)
    a = [row[:] + [b[i]] for i, row in enumerate(a)]
    size = [max(map(abs, row[:n])) or 1.0 for row in a]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(a[r][c]) / size[r])
        if abs(a[p][c]) < 1e-11 * size[p]:
            return None
        a[c], a[p], size[c], size[p] = a[p], a[c], size[p], size[c]
        for r in range(c + 1, n):
            f = a[r][c] / a[c][c]
            if f:
                row, top = a[r], a[c]
                for k in range(c, n + 1):
                    row[k] -= f * top[k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (a[r][n] - math.fsum(a[r][k] * x[k] for k in range(r + 1, n))) / a[r][r]
    return x


def stiffness(e, a, i, l):
    n, s, m, c = e * a / l, 12 * e * i / l**3, 6 * e * i / l**2, 4 * e * i / l
    return [[n, 0, 0, -n, 0, 0], [0, s, m, 0, -s, m], [0, m, c, 0, -m, c / 2],
            [-n, 0, 0, n, 0, 0], [0, -s, -m, 0, s, -m], [0, m, c / 2, 0, -m, c]]


def released(k, f, ends):
    """Take the turning of a hinged end out of a member. Gives back how to find it again."""
    k, f, found = [r[:] for r in k], f[:], []
    for e in ends:
        d = k[e][e]
        row = k[e][:]
        found.append((e, row, f[e], d))
        if d:
            f = [f[r] - k[r][e] * found[-1][2] / d for r in range(6)]
            k = [[k[r][c] - k[r][e] * row[c] / d for c in range(6)] for r in range(6)]
    return k, f, found


def read(s, get):
    """Numbers of a system. `get(formula, unit, what)` works them from the givens."""
    nodes = {n: (get(p[0], "m", f"node {n}"), get(p[1], "m", f"node {n}")) for n, p in s["nodes"].items()}
    members = {}
    for name, m in s["members"].items():
        for end in m["ends"]:
            if end not in nodes:
                raise qn.Refused(f"member {name} ends at {end}, which is no node")
        x = dict(ends=m["ends"], E=get(m["E"], "Pa", f"{name} E"), A=get(m["A"], "m^2", f"{name} A"), hinge=m.get("hinge", []),
                 I=get(m["I"], "m^4", f"{name} I") if "I" in m else None)
        if x["I"] is None:  # a member with no I is a bar: hinged at both ends
            x["hinge"] = ["start", "end"]
            x["I"] = 1e-4 * x["A"] * math.dist(nodes[m["ends"][0]], nodes[m["ends"][1]])**2
            x["bar"] = True
        for key, u in (("S", "m^3"), ("alpha", "K^-1"), ("K", "1"), ("I_weak", "m^4")):
            if key in m:
                x[key] = get(m[key], u, f"{name} {key}")
        if set(x["hinge"]) - {"start", "end"} or min(x["E"], x["A"], x["I"]) <= 0 or math.dist(*(nodes[e] for e in m["ends"])) <= 0:
            raise qn.Refused(f"member {name}: hinge, E, A, I or length")
        members[name] = x
    supports = {n: list(d) for n, d in s["supports"].items()}
    for n, d in supports.items():
        if n not in nodes or not d or set(d) - {"x", "y", "turn"}:
            raise qn.Refused(f"support {n}")
    loads = []
    for p in s["loads"]:
        q = {"case": p["case"]}
        if ("node" in p) == ("member" in p):
            raise qn.Refused("a load is on a node or on a member")
        if "node" in p:
            q["node"] = p["node"]
            q.update(fx=get(p.get("fx", 0), "N", "fx"), fy=get(p.get("fy", 0), "N", "fy"), m=get(p.get("m", 0), "N*m", "m"))
        else:
            q["member"] = p["member"]
            q.update(wx=get(p.get("wx", 0), "N/m", "wx"), wy=get(p.get("wy", 0), "N/m", "wy"), dT=get(p.get("dT", 0), "K", "dT"))
            if q["dT"] and "alpha" not in members.get(p["member"], {}):
                raise qn.Refused(f"member {p['member']} is heated and has no alpha")
        if p.get("node", p.get("member")) not in (nodes if "node" in p else members):
            raise qn.Refused("a load is on nothing")
        loads.append(q)
    if 3 * len(nodes) > MOST:
        raise qn.Refused(f"over {MOST // 3} nodes")
    return dict(nodes=nodes, members=members, supports=supports, loads=loads)


def drop(s, what):
    """The structure without one member or support."""
    kind, _, name = what.partition(".")
    if kind not in ("member", "support") or name not in s[kind + "s"]:
        raise qn.Refused(f"nothing called {what} to take away")
    out = {**s, kind + "s": {k: v for k, v in s[kind + "s"].items() if k != name}}
    if kind == "member":
        out["loads"] = [p for p in s["loads"] if p.get("member") != name]
        out["lost_load"] = any(p.get("member") == name for p in s["loads"])
    return out


def run(s, factor):
    """Values, proofs and faults of one scenario. `factor(case)` scales a load case."""
    place = {n: 3 * i for i, n in enumerate(s["nodes"])}
    size = 3 * len(place)
    k, f = [[0.0] * size for _ in range(size)], [0.0] * size
    applied = {n: [0.0, 0.0, 0.0] for n in place}
    for p in s["loads"]:
        if "node" in p:
            for i, key in enumerate(("fx", "fy", "m")):
                applied[p["node"]][i] += factor(p["case"]) * p[key]
    for n, v in applied.items():
        for i in range(3):
            f[place[n] + i] += v[i]
    kept = {}
    for name, m in s["members"].items():
        (x1, y1), (x2, y2) = (s["nodes"][e] for e in m["ends"])
        l = math.hypot(x2 - x1, y2 - y1)
        c, si = (x2 - x1) / l, (y2 - y1) / l
        wx = wy = heat = 0.0
        for p in s["loads"]:
            if p.get("member") == name:
                g = factor(p["case"])
                wx, wy, heat = wx + g * p["wx"], wy + g * p["wy"], heat + g * p["dT"]
        ax, q = wx * c + wy * si, -wx * si + wy * c
        push = m["E"] * m["A"] * m.get("alpha", 0.0) * heat
        held = [-ax * l / 2 + push, -q * l / 2, -q * l * l / 12, -ax * l / 2 - push, -q * l / 2, q * l * l / 12]
        ends = [e for e, w in ((2, "start"), (5, "end")) if w in m["hinge"]]
        kl, fl, found = released(stiffness(m["E"], m["A"], m["I"], l), held, ends)
        t = [[c, si, 0], [-si, c, 0], [0, 0, 1]]
        where = [place[m["ends"][0]] + i for i in range(3)] + [place[m["ends"][1]] + i for i in range(3)]
        for r in range(6):
            for i in range(3):
                row = 3 * (r // 3) + i
                turn = t[r % 3][i]
                f[where[row]] -= turn * fl[r]
                for q2 in range(6):
                    for j in range(3):
                        k[where[row]][where[3 * (q2 // 3) + j]] += turn * kl[r][q2] * t[q2 % 3][j]
        kept[name] = dict(l=l, c=c, s=si, t=t, kl=kl, fl=fl, found=found, where=where, ax=ax, q=q, heat=heat, m=m)
    fixed = {place[n] + "x y turn".split().index(d) for n, ds in s["supports"].items() for d in ds}
    # A joint where everything is hinged turns freely and carries no moment: hold it.
    for n, at in place.items():
        if at + 2 not in fixed and k[at + 2][at + 2] <= 1e-9 * max(k[at][at], k[at + 1][at + 1], 1e-300) and applied[n][2] == 0:
            fixed.add(at + 2)
    free = [i for i in range(size) if i not in fixed]
    # Lengths of about a metre and turns are of one size, so rows are scaled by their pivots only.
    d = solve([[k[r][c] for c in free] for r in free], [f[r] for r in free]) if free else []
    if d is None:
        return dict(values={}, proofs=[], fault=("unstable", "the structure can move without resistance"))
    u = [0.0] * size
    for i, v in zip(free, d):
        u[i] = v
    return prove(s, place, kept, u, applied)


def prove(s, place, kept, u, applied):
    values, joint = {}, {n: applied[n][:] for n in place}
    gap = 0.0
    span = max([k["l"] for k in kept.values()] or [1.0])
    for name, k in kept.items():
        m, l, t = k["m"], k["l"], k["t"]
        g = [u[w] for w in k["where"]]
        v = [sum(t[r % 3][i] * g[3 * (r // 3) + i] for i in range(3)) for r in range(6)]
        for e, row, fe, dd in reversed(k["found"]):
            v[e] = 0.0
            v[e] = -(fe + sum(row[c] * v[c] for c in range(6))) / dd if dd else 0.0
        end = [k["fl"][r] + sum(k["kl"][r][c] * v[c] for c in range(6)) for r in range(6)]
        for r in range(6):
            n = m["ends"][r // 3]
            for i in range(3):
                joint[n][i] -= t[r % 3][i] * end[r]
        # From here on statics and the bending law alone: start forces, load, curvature M / EI.
        ei, ea = m["E"] * m["I"], m["E"] * m["A"]
        shear = lambda x: end[1] + k["q"] * x                                   # noqa: E731
        bend = lambda x: -end[2] + end[1] * x + k["q"] * x * x / 2              # noqa: E731
        force = lambda x: -end[0] - k["ax"] * x                                 # noqa: E731
        turn, low = (v[2] if "start" not in m["hinge"] else None), v[1]
        first = lambda x: (-end[2] * x + end[1] * x**2 / 2 + k["q"] * x**3 / 6) / ei            # noqa: E731
        second = lambda x: (-end[2] * x**2 / 2 + end[1] * x**3 / 6 + k["q"] * x**4 / 24) / ei   # noqa: E731
        if turn is None:
            turn = v[2]
        sag = lambda x: low + turn * x + second(x)                              # noqa: E731
        gap = max(gap, abs(sag(l) - v[4]))
        if "end" not in m["hinge"]:
            gap = max(gap, abs(turn + first(l) - v[5]) * l)
        gap = max(gap, abs(v[0] + (force(0) + force(l)) / 2 * l / ea + m.get("alpha", 0.0) * k["heat"] * l - v[3]))
        at = [l * i / 40 for i in range(41)]
        if k["q"] and 0 < -end[1] / k["q"] < l:
            at.append(-end[1] / k["q"])
        moments, forces = [bend(x) for x in at], [force(x) for x in at]
        out = {"moment": (max(map(abs, moments)), "N*m"), "shear": (max(abs(shear(0)), abs(shear(l))), "N"),
               "tension": (max(max(forces), 0.0), "N"), "compression": (max(-min(forces), 0.0), "N"),
               "sag": (max(abs(sag(x) - v[1] - (v[4] - v[1]) * x / l) for x in at), "m"),
               "movement": (max(math.hypot(sag(x), v[0] + (v[3] - v[0]) * x / l) for x in at), "m")}
        if "S" in m or m.get("bar"):
            out["stress"] = (max(abs(p) / m["A"] + (abs(b) / m["S"] if "S" in m else 0.0) for p, b in zip(forces, moments)), "Pa")
        if "K" in m:
            weak = min(m["I"], m.get("I_weak", m["I"])) if not m.get("bar") else m.get("I_weak")
            if weak is None:
                raise qn.Refused(f"bar {name} has K and no I_weak")
            out["buckling"] = (out["compression"][0] * (m["K"] * l)**2 / (math.pi**2 * m["E"] * weak), "1")
        values.update({f"{name}.{a}": b for a, b in out.items()})
    size = max([abs(x) for v in applied.values() for x in v] + [abs(k["q"]) * k["l"] + abs(k["ax"]) * k["l"] for k in kept.values()]
               + [abs(v[0]) for q, v in values.items() if q.split(".")[1] in ("tension", "compression", "shear")] + [1e-12])
    loose = 0.0
    for n, r in joint.items():
        held = s["supports"].get(n, [])
        for i, d in enumerate(("x", "y", "turn")):
            if d in held:
                values[f"{n}.reaction_{d}"] = (-r[i], "N" if i < 2 else "N*m")
            else:
                loose = max(loose, abs(r[i]) / (1 if i < 2 else span))
        up = values.get(f"{n}.reaction_y")
        if up:
            values[f"{n}.uplift"] = (max(-up[0], 0.0), "N")
    for n, at in place.items():
        values[f"{n}.along"], values[f"{n}.up"] = (u[at], "m"), (u[at + 1], "m")
        values[f"{n}.drift"], values[f"{n}.drop"] = (abs(u[at]), "m"), (max(-u[at + 1], 0.0), "m")
    values["movement"] = (max([v[0] for q, v in values.items() if q.endswith(".movement")] or [0.0]), "m")
    proofs = [("joints balance", loose / size, 1e-6), ("members meet their joints", gap / max(values["movement"][0], 1e-9 * span), 1e-6)]
    fault = ("moves_too_far", "movement is over a tenth of the longest member, past small-movement theory") if values["movement"][0] > span / 10 else None
    return dict(values=values, proofs=proofs, fault=fault, soft=bool(fault))
