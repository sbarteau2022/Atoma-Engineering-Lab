"""Work every scenario of a case and hold the answers to its limits. Standard library only.

A case names its givens with their sources, its systems, its scenarios and its limits.
`pass` needs all of it: sourced numbers, a proved solution, an estimate worked another
way that agrees, every event the brief asks for, and every limit met in every scenario
and at every end of the tolerances. What cannot be decided is `review`.
Provenance: written here for the om-ple scenario bench, 2026-12-31.
"""
import itertools
import json
import math
import re

import frame
import ground
import heat
import lateral
import power
import quantity as qn
import tank
import vessel
import water

SCHEMA = "ple-scenario/1"
KINDS = {k.KIND: k for k in (frame, ground, lateral, water, water.Basin, vessel, tank, power, heat, heat.Plant)}
MOST_RUNS, MOST_SPREAD = 4000, 6
NEAR = 1e-9  # share of a limit, for arithmetic only


def keys(v, need, where, more=()):
    if not isinstance(v, dict):
        raise qn.Refused(f"{where} must be an object")
    missing, extra = set(need) - set(v), set(v) - set(need) - set(more)
    if missing or extra:
        raise qn.Refused(f"{where}: missing {sorted(missing)}, not understood {sorted(extra)}")


# What each part of a system may hold. A key that nobody reads must not look as if it was checked.
ALLOWED = {
    "frame": dict(top=("nodes", "members", "supports", "loads"), nodes=None, supports=None,
                  members=("ends", "E", "A", "I", "S", "K", "alpha", "I_weak", "hinge"), loads=("case", "node", "member", "fx", "fy", "m", "wx", "wy", "dT")),
    "footing": dict(top=("width", "length", "friction", "loads", "clay"), loads=("case", "N", "M", "H"), clay=None),
    "lateral": dict(top=("length", "depth", "behaviour", "accidental", "walls", "loads"), walls=("at", "length", "stiffness"), loads=("case", "w")),
    "pipe": dict(top=("diameter", "length", "roughness", "density", "viscosity", "gravity", "fittings", "rise", "loads"), loads=("case", "flow")),
    "basin": dict(top=("area", "start_level", "top_level", "gravity", "outlets", "loads"), outlets=("kind", "c", "length", "level", "area"), loads=("case", "inflow"), area=None),
    "tank": dict(top=("radius", "height", "gravity", "corrosion", "empty_weight", "rings", "loads"), rings=("bottom", "wall"), loads=("case", "level", "density", "overturning")),
    "feeder": dict(top=("voltage", "phases", "length", "resistance", "reactance", "power_factor", "ampacity", "sets", "derate", "breaker", "source_fault", "loads"),
                   loads=("case", "current", "power")),
    "wall": dict(top=("inside_film", "outside_film", "layers", "loads"), layers=("thickness", "conductivity"), loads=("case", "inside", "outside")),
    "cooling": dict(top=("units", "supply", "flow", "density", "specific_heat", "store", "ceiling", "flow_by_unit", "loads"), loads=("case", "heat"), units=None),
    "vessel": dict(top=("shape", "ends", "inside_radius", "wall", "corrosion", "E", "poisson", "loads"), loads=("case", "inside", "outside")),
}


def shape(name, s):
    rule = ALLOWED[s["kind"]]
    keys(s, (), f"system {name}", ("kind",) + rule["top"])
    for part, allowed in rule.items():
        if part != "top" and allowed and part in s:
            for x in s[part].values() if isinstance(s[part], dict) else s[part]:
                keys(x, (), f"{part} of {name}", allowed)
    if "clay" in s:
        keys(s["clay"], ("spread", "footing_depth", "overburden", "layers"), f"clay of {name}")
        for y in s["clay"]["layers"]:
            keys(y, ("thickness", "weight", "Cc", "Cr", "e0", "preload"), f"layer of {name}", ("compressible",))


def said(x, pattern=r"[^\W\d_]{2}"):
    """Whether something is words: null, 0 or an empty list names no source."""
    return isinstance(x, str) and re.search(pattern, x) is not None


def once(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise qn.Refused(f"key given twice: {k}")
        out[k] = v
    return out


def nonumber(x):
    raise qn.Refused(f"not a number: {x}")


def load(text):
    try:
        c = json.loads(text, object_pairs_hook=once, parse_constant=nonumber)
    except (json.JSONDecodeError, RecursionError) as fault:
        raise qn.Refused(f"not JSON: {fault}") from None
    keys(c, ("schema", "name", "givens", "systems", "scenarios", "limits", "required_events"), "case", ("derived", "note"))
    if c["schema"] != SCHEMA:
        raise qn.Refused(f"schema {c['schema']!r}")
    for g, v in c["givens"].items():
        if not re.fullmatch(r"[A-Za-z_]\w*", g):
            raise qn.Refused(f"given {g!r} is no name")
        keys(v, ("value", "unit"), f"given {g}", ("source", "plus", "minus"))
        for k in ("value", "plus", "minus"):
            if k in v and (isinstance(v[k], bool) or not isinstance(v[k], (int, float))):
                raise qn.Refused(f"given {g}: {k} must be a number")
        if v.get("plus", 0) < 0 or v.get("minus", 0) < 0:
            raise qn.Refused(f"given {g}: tolerances are not negative")
    if not c["systems"] or not c["scenarios"] or not c["limits"]:
        raise qn.Refused("a case needs a system, a scenario and a limit")
    for n, s in c["systems"].items():
        if not isinstance(s, dict) or s.get("kind") not in KINDS:
            raise qn.Refused(f"system {n}: kind must be one of {sorted(KINDS)}")
        shape(n, s)
    if not isinstance(c["required_events"], list) or not all(said(e) for e in c["required_events"]):
        raise qn.Refused("required_events lists what the brief asks for, and is [] where it asks for nothing")
    names = set()
    for s in c["scenarios"]:
        if not isinstance(s.get("remove", []), list):
            raise qn.Refused("remove is a list")
        keys(s, ("name", "factors"), "scenario", ("remove", "event"))
        if s["name"] in names:
            raise qn.Refused(f"scenario {s['name']} is given twice")
        names.add(s["name"])
        if "event" in s:
            keys(s["event"], ("kind",), f"event of {s['name']}", ("level", "source"))
    for x in c["limits"]:
        keys(x, ("id", "quantity"), "limit", ("most", "least", "source", "estimate"))
        if not isinstance(x["id"], str) or not x["id"].strip():
            raise qn.Refused("a limit has no id")
        if ("most" in x) == ("least" in x):
            raise qn.Refused(f"limit {x['id']}: give most or least")
        if "estimate" in x:
            keys(x["estimate"], ("value", "scenario", "by"), f"estimate of {x['id']}", ("within",))
            if x["estimate"]["scenario"] not in names:
                raise qn.Refused(f"estimate of {x['id']}: no scenario {x['estimate']['scenario']}")
    if len({x["id"] for x in c["limits"]}) != len(c["limits"]):
        raise qn.Refused("a limit id is used twice")
    return c


def names_of(c, ends, bare):
    """The givens at one end of their tolerances, and what is derived from them."""
    out = {}
    for g, v in c["givens"].items():
        f, d = qn.unit(v["unit"])
        zero = qn.READING.get(v["unit"], (0, 0))[1]
        out[g] = qn.Q((v["value"] + zero + ends.get(g, 0) * v.get("plus" if ends.get(g, 0) > 0 else "minus", 0)) * f, d)
    for g, text in c.get("derived", {}).items():
        if g in out:
            raise qn.Refused(f"{g} is both given and derived")
        out[g] = qn.work(text, out, bare)
    return out


def one(c, ends, bare, wanted):
    """Every scenario at one end of the tolerances."""
    names = names_of(c, ends, bare)

    def get(text, unit, what):
        q = qn.work(text, names, bare)
        if unit is None:  # a weir's c
            if q.d != qn.NONE:
                raise qn.Refused(f"{what}: give a weir coefficient as a plain number in metres and seconds")
            return q.v
        return qn.need(q, unit, what)
    cases = {p["case"] for s in c["systems"].values() for p in s["loads"]}
    read = {n: KINDS[s["kind"]].read(s, get) for n, s in c["systems"].items()}
    for s in c["scenarios"]:
        if wanted and s["name"] not in wanted:
            continue
        if set(s["factors"]) - cases:
            raise qn.Refused(f"scenario {s['name']} names a load nobody has: {sorted(set(s['factors']) - cases)}")
        f = {k: get(v, "1", f"factor of {k}") for k, v in s["factors"].items()}
        gone = {}
        for r in s.get("remove", []):
            system, _, part = r.partition(".")
            if system not in read:
                raise qn.Refused(f"no system {system} to take {r} from")
            gone.setdefault(system, []).append(part)
        for n, x in read.items():
            kind = KINDS[c["systems"][n]["kind"]]
            for part in gone.get(n, []):
                x = kind.drop(x, part)
            answer = kind.run(x, lambda case: f.get(case, 0.0))
            answer["gone"] = {p.partition(".")[2] for p in gone.get(n, [])}
            answer["lost_load"] = bool(gone.get(n)) and x.get("lost_load", False) if isinstance(x, dict) else False
            yield s["name"], n, answer, names


def judge(c):
    rows, bare = [], set()

    def row(item, status, code, measured=None, allowed=None, evidence="", **more):
        rows.append(dict(item=item, status=status, code=None if status == "pass" else code, measured=measured, allowed=allowed, evidence=evidence, **more))
    loose = [g for g, v in c["givens"].items() if v.get("plus") or v.get("minus")]
    if len(loose) > MOST_SPREAD:
        row("tolerances", "review", "too_many_tolerances", len(loose), MOST_SPREAD, "every pair of ends is worked, so at most 6 givens may vary")
        loose = []
    ends = [{}] + [dict(zip(loose, e)) for e in itertools.product((-1, 1), repeat=len(loose))] * bool(loose)
    if len(ends) * len(c["scenarios"]) * len(c["systems"]) > MOST_RUNS:
        raise qn.Refused(f"over {MOST_RUNS} runs")
    worst, faults, proofs, first = {}, {}, {}, {}
    targets = {x["id"]: x for x in c["limits"]}
    for e in ends:
        for scenario, system, a, names in one(c, e, bare, None):
            place = f"{system} in {scenario}"
            if a["fault"]:
                faults.setdefault((place, a["fault"][0]), (a["fault"][1], "review" if a.get("soft") else "fail", e))
            if a["lost_load"]:
                faults.setdefault((place, "load_left_with_member"), ("a member was taken away with the load it carried; say where the load goes", "review", e))
            for what, off, most in a["proofs"]:
                old = proofs.get(what, (0.0,))[0]
                proofs[what] = (max(old, off if math.isfinite(off) else math.inf), most)
            for i, x in targets.items():
                head, _, q = x["quantity"].partition(".")
                if head != system:
                    continue
                if q.partition(".")[0] in a["gone"]:  # what was taken away has nothing to measure
                    first.setdefault((i, scenario), True)
                    continue
                if q not in a["values"]:
                    first.setdefault((i, scenario), bool(a["fault"]))
                    continue
                first[(i, scenario)] = True
                value, unit = a["values"][q]
                bound = qn.need(qn.work(x.get("most", x.get("least")), names, bare), unit, f"limit {i}")
                up = "most" in x
                other = a.get("other", {}).get(q)
                miss = (value - bound if up else bound - value) / max(abs(bound), 1e-30)
                if bound == 0:
                    miss = value if up else -value
                note = dict(value=value, bound=bound, unit=unit, scenario=scenario, ends=e, miss=miss, other=other,
                            turns=other is not None and (other > bound if up else other < bound))
                w = worst.setdefault(i, dict(by={}, all=None, turns=None))
                if w["all"] is None or miss > w["all"]["miss"]:
                    w["all"] = note
                if note["turns"]:
                    w["turns"] = note
                if not e:
                    w["by"][scenario] = note
    unsourced = sorted(g for g, v in c["givens"].items() if not said(v.get("source")))
    row("sources of the givens", "review" if unsourced else "pass", "given_without_source", unsourced, [], "every given names a document or clause")
    row("numbers in formulas", "review" if bare else "pass", "number_without_source", sorted(bare), [], "only 0, 1, 2, 3, 4 and 0.5 may stand without a name")
    met, cases = {}, {p["case"] for s in c["systems"].values() for p in s["loads"]}
    for s in c["scenarios"]:
        left = sorted(cases - set(s["factors"]))
        if left:
            row(f"loads of {s['name']}", "review", "load_left_out", left, [], "every load has a factor in every scenario, 0 where it does not act")
        if "event" in s:
            v = s["event"]
            full = said(v.get("level"), r"\d") and said(v.get("source"))
            met[v["kind"]] = met.get(v["kind"], False) or bool(full)
            row(f"event of {s['name']}", "pass" if full else "review", "event_without_level", v, None, "an extreme event needs its level (such as a return period) and a source")
    for k in c.get("required_events", []):
        row(f"event {k}", "pass" if k in met else "review", "event_not_worked", k in met, True, "asked for by the brief")
    for (place, code), (why, status, e) in sorted(faults.items()):
        row(place, status, code, None, None, why, ends=e)
    for what, (off, most) in sorted(proofs.items()):
        row(what, "pass" if off <= most else "review", "not_proved", off, most, "largest over every scenario and tolerance")
    for i, x in targets.items():
        w = worst.get(i)
        blank = sorted(s for (j, s), ok in first.items() if j == i and not ok)
        if not w or blank or not any(j == i for j, _ in first):
            row(i, "review", "not_measured", None, x["quantity"], f"no such quantity in {blank or 'any scenario'}")
            if not w:
                continue
        n = w["all"]
        ok = n["miss"] <= NEAR
        row(i, "pass" if ok else "fail", "limit_missed", n["value"], ["at most" if "most" in x else "at least", n["bound"]], f"worst of all in {n['scenario']}",
            unit=n["unit"], quantity=x["quantity"], share=abs(n["value"] / n["bound"]) if n["bound"] else None, scenario=n["scenario"], ends=n["ends"],
            by_scenario={k: v["value"] for k, v in w["by"].items()})
        if not said(x.get("source")):
            row(f"{i} source", "review", "limit_without_source", None, None, "a limit names a document or clause")
        if w["turns"] and ok:
            row(f"{i} by the other method", "review", "method_decides", w["turns"]["other"], n["bound"], f"a second accepted method misses the limit in {w['turns']['scenario']}")
        if "estimate" not in x:
            row(f"{i} estimate", "review", "no_estimate", None, None, "a value worked another way, such as by hand in the calculator, guards against the wrong model")
            continue
        g = x["estimate"]
        at = w["by"].get(g["scenario"])
        if at is None:
            row(f"{i} estimate", "review", "no_estimate", None, None, f"nothing was measured in {g['scenario']}")
            continue
        near = qn.need(qn.work(g.get("within", "0.2"), names_of(c, {}, set()), set()),
                       "1", f"relative tolerance of {i}")
        # The coefficients of a hand formula, such as 5/384, are its own.
        want = qn.need(qn.work(g["value"], names_of(c, {}, set()), set()), at["unit"], f"estimate of {i}")
        off = abs(at["value"] - want) / max(abs(want), 1e-30)
        row(f"{i} estimate", "pass" if 0 < near <= 0.3 and off <= near else "review", "estimate_disagrees", at["value"], want, f"{off:.1%} apart, {near:.0%} allowed, never over 30%; by {g['by']}", unit=at["unit"])
        if not said(g["by"]):
            row(f"{i} estimate", "review", "no_estimate", None, None, "the estimate does not say how it was worked")
    states = {r["status"] for r in rows}
    bad = sorted((r for r in rows if r["code"] == "limit_missed"), key=lambda r: -(r["share"] or math.inf))
    return dict(status="fail" if "fail" in states else "review" if "review" in states else "pass",
                reasons=sorted({r["code"] for r in rows if r["status"] == "fail"}), review_reasons=sorted({r["code"] for r in rows if r["status"] == "review"}),
                fails_first=bad[0]["item"] if bad else None, runs=len(ends) * len(c["scenarios"]) * len(c["systems"]), checks=rows)
