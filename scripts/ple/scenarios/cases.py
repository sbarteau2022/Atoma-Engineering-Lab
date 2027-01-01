"""Cases with answers worked by hand from textbook formulas, and cases that must not pass.
The answers are typed as numbers, not computed here, so a slip in the bench shows.
Provenance: written here for the om-ple scenario bench, 2026-12-31.
"""
import copy

DOC = "test basis"


def g(value, unit, **more):
    return dict(value=value, unit=unit, source=DOC, **more)


STEEL = dict(E=g(200, "GPa"), A=g(5000, "mm^2"), I=g(8000, "cm^4"), S=g(500, "cm^3"), w=g(10, "kN/m"), L=g(6, "m"))
BAR = dict(E="E", A="A", I="I", S="S")


def case(givens, systems, scenarios=None, limits=None, **more):
    return dict(schema="ple-scenario/1", name="test", givens=givens, systems=systems, scenarios=scenarios or [dict(name="all", factors={"D": 1})],
                limits=limits or [], **{"required_events": [], **more})


def frame(nodes, members, supports, loads):
    return dict(kind="frame", nodes=nodes, members=members, supports=supports, loads=loads)


def beam(supports, nodes=None, members=None, loads=None):
    nodes = nodes or dict(a=["0", "0"], b=["L", "0"])
    members = members or dict(m=dict(ends=["a", "b"], **BAR))
    return dict(s=frame(nodes, members, supports, loads or [dict(case="D", member=m, wy="-w") for m in members]))


def answers():
    """(name, case, {quantity: value in SI}, largest share it may be off)."""
    pin, roll, fix = ["x", "y"], ["y"], ["x", "y", "turn"]
    out = [
        ("simple beam", case(STEEL, beam(dict(a=pin, b=roll))), {"m.moment": 45e3, "m.shear": 30e3, "m.sag": 0.010546875, "m.stress": 90e6, "a.reaction_y": 30e3}, 1e-9),
        ("beam fixed at both ends", case(STEEL, beam(dict(a=fix, b=fix))), {"m.moment": 30e3, "m.sag": 0.002109375}, 1e-9),
        ("propped cantilever", case(STEEL, beam(dict(a=fix, b=roll))), {"m.moment": 45e3, "a.reaction_y": 37.5e3, "b.reaction_y": 22.5e3}, 1e-9),
        ("two equal spans", case(STEEL, beam(dict(a=pin, b=roll, c=roll), dict(a=["0", "0"], b=["L", "0"], c=["2*L", "0"]),
         dict(m=dict(ends=["a", "b"], **BAR), n=dict(ends=["b", "c"], **BAR)))), {"b.reaction_y": 75e3, "a.reaction_y": 22.5e3, "m.moment": 45e3}, 1e-9),
        ("beam with a hinge", case(dict(STEEL, L=g(4, "m")), beam(dict(a=fix, c=roll), dict(a=["0", "0"], b=["L", "0"], c=["2*L", "0"]),
         dict(m=dict(ends=["a", "b"], hinge=["end"], **BAR), n=dict(ends=["b", "c"], **BAR)))), {"m.moment": 160e3, "c.reaction_y": 20e3, "a.reaction_y": 60e3}, 1e-9),
        ("sloping beam", case(STEEL | dict(x=g(4, "m"), y=g(3, "m")), beam(dict(a=pin, b=roll), dict(a=["0", "0"], b=["x", "y"]))), {"m.moment": 25e3, "m.compression": 15e3, "m.tension": 15e3}, 1e-9),
        ("pipe pressure in psi", case(dict(r=g(10, "in"), t=g(0.5, "in"), E=g(29000, "ksi"), nu=g(0.3, "1"), p=g(500, "psi")),
            dict(s=dict(kind="vessel", shape="cylinder", inside_radius="r", wall="t", E="E", poisson="nu", loads=[dict(case="D", inside="p")]))), {"hoop": 70.7133e6}, 1e-4),
        # 1 kip/ft on 20 ft: 50 kip ft, 10 kip, 10 ksi on 60 in3, 5 w L^4 / 384 E I = 0.15517 in on 800 in4
        ("beam in US units", case(dict(E=g(29000, "ksi"), A=g(10, "in^2"), I=g(800, "in^4"), S=g(60, "in^3"), w=g(1000, "plf"), L=g(20, "ft")), beam(dict(a=pin, b=roll))),
         {"m.moment": 67790.9, "a.reaction_y": 44482.2, "m.stress": 68.9476e6, "m.sag": 0.00394138}, 1e-5),
        ("cantilever with an end load", case(STEEL | dict(L=g(3, "m"), P=g(5, "kN")), beam(dict(a=fix), loads=[dict(case="D", node="b", fy="-P")])),
         {"m.moment": 15e3, "movement": 0.0028125}, 1e-9),
        ("portal pushed sideways", case(STEEL | dict(A=g(1, "m^2"), h=g(4, "m"), H=g(20, "kN")), dict(s=frame(
            dict(a=["0", "0"], b=["0", "h"], c=["L", "h"], d=["L", "0"]),
            {n: dict(ends=e, **BAR) for n, e in (("left", ["a", "b"]), ("top", ["b", "c"]), ("right", ["c", "d"]))},
            dict(a=pin, d=pin), [dict(case="D", node="b", fx="H")]))), {"top.moment": 40e3, "a.uplift": 13333.3333, "d.reaction_y": 13333.3333, "b.drift": 0.0233333}, 1e-4),
        ("wall bracket of two bars", case(dict(E=g(200, "GPa"), A=g(1000, "mm^2"), x=g(4, "m"), y=g(3, "m"), P=g(30, "kN")), dict(s=frame(
            dict(a=["0", "0"], b=["0", "y"], c=["x", "0"]), dict(strut=dict(ends=["a", "c"], E="E", A="A"), tie=dict(ends=["b", "c"], E="E", A="A")),
            dict(a=pin, b=pin), [dict(case="D", node="c", fy="-P")]))), {"tie.tension": 50e3, "strut.compression": 40e3, "tie.stress": 50e6}, 1e-9),
        ("bar heated between walls", case(STEEL | dict(al=g(12e-6, "K^-1"), dT=g(50, "K")), dict(s=frame(dict(a=["0", "0"], b=["L", "0"]),
            dict(m=dict(ends=["a", "b"], alpha="al", **BAR)), dict(a=fix, b=fix), [dict(case="D", member="m", dT="dT")]))), {"m.compression": 600e3, "m.stress": 120e6}, 1e-9),
        ("column that may buckle", case(STEEL | dict(L=g(4, "m"), P=g(100, "kN"), K=g(1, "1")), dict(s=frame(dict(a=["0", "0"], b=["0", "L"]),
            dict(m=dict(ends=["a", "b"], K="K", **BAR)), dict(a=pin, b=["x"]), [dict(case="D", node="b", fy="-P")]))), {"m.buckling": 0.0101321184, "m.compression": 100e3}, 1e-7),
    ]
    foot = dict(B=g(2, "m"), L=g(3, "m"), N=g(600, "kN"), M=g(120, "kN*m"), H=g(60, "kN"), mu=g(0.4, "1"))
    pad = lambda **k: dict(s=dict(kind="footing", width="B", length="L", friction="mu", loads=[dict(case="D", N="N", M="M", H="H")], **k))  # noqa: E731
    out += [
        ("footing under load and moment", case(foot, pad()), {"pressure": 140e3, "least_pressure": 60e3, "sliding": 0.25, "overturning_margin": 7.5}, 1e-9),
        ("footing part lifted", case(foot | dict(M=g(450, "kN*m")), pad()), {"pressure": 266666.6667, "contact": 0.75}, 1e-9),
        ("clay under a pad", case(dict(B=g(2, "m"), L=g(2, "m"), N=g(400, "kN"), M=g(0, "kN*m"), H=g(0, "kN"), mu=g(0.4, "1"), o=g(20, "kPa"), y=g(20, "kN/m^3"),
            t1=g(1, "m"), t2=g(0.2, "m"), Cc=g(0.3, "1"), Cr=g(0.05, "1"), e0=g(1, "1"), pc=g(10, "kPa"), z=g(1, "m")),
            pad(clay=dict(spread="2:1", footing_depth="z", overburden="o", layers=[
                dict(thickness="t1", weight="y", Cc="Cc", Cr="Cr", e0="e0", preload="pc", compressible=False),
                dict(thickness="t2", weight="y", Cc="Cc", Cr="Cr", e0="e0", preload="pc")]))), {"settlement": 0.0089839}, 1e-4),
    ]
    roof = dict(L=g(60, "m"), D=g(20, "m"), w=g(5, "kN/m"), b=g(10, "m"), k1=g(1, "kN/mm"), k3=g(3, "kN/mm"), ac=g(5, "%"))
    side = lambda way, walls, **k: dict(s=dict(kind="lateral", length="L", depth="D", behaviour=way, walls=walls, loads=[dict(case="D", w="w")], **k))  # noqa: E731
    out += [
        ("flexible roof on three walls", case(roof, side("flexible", dict(a=dict(at="0", length="b"), b=dict(at="L/2", length="b"), c=dict(at="L", length="b")))),
         {"a.force": 75e3, "b.force": 150e3, "b.unit_shear": 15e3, "b.diaphragm_shear": 3750, "chord": 28125}, 1e-9),
        ("flexible roof with overhangs", case(roof, side("flexible", dict(a=dict(at="L/4", length="b"), c=dict(at="3*L/4", length="b")))),
         {"a.force": 150e3, "a.diaphragm_shear": 3750, "chord": 28125}, 1e-9),
        ("stiff roof on two walls", case(roof, side("rigid", dict(a=dict(at="0", length="b", stiffness="k1"), c=dict(at="L", length="b", stiffness="k3")), accidental="ac")),
         {"a.force": 165e3, "c.force": 165e3}, 1e-9),
        ("stiff roof on three walls", case(roof, side("rigid", dict(a=dict(at="0", length="b", stiffness="k1"), m=dict(at="L/2", length="b", stiffness="k1"),
            c=dict(at="L", length="b", stiffness="k1")))), {"a.force": 100e3, "m.force": 100e3, "a.diaphragm_shear": 5000}, 1e-9),
    ]
    pipe = dict(d=g(0.05, "m"), l=g(10, "m"), e=g(0, "mm"), rho=g(900, "kg/m^3"), mu=g(0.1, "Pa*s"), gr=g(9.81, "m/s^2"), q=g(0.1, "L/s"))
    line = dict(s=dict(kind="pipe", diameter="d", length="l", roughness="e", density="rho", viscosity="mu", gravity="gr", loads=[dict(case="D", flow="q")]))
    pond = dict(a=g(1000, "m^2"), top=g(3, "m"), gr=g(9.81, "m/s^2"), q=g(1, "m^3/s"), t=g(1000, "s"), c=g(1.7, "1"), b=g(4, "m"), lip=g(1, "m"))
    pool = lambda **k: dict(s=dict(kind="basin", area=[["0", "a"], ["top", "a"]], start_level="0", top_level="top", gravity="gr", outlets=k,  # noqa: E731
                                   loads=[dict(case="D", inflow=[["0", "q"], ["t", "q"]])]))
    out += [
        ("smooth slow oil", case(pipe, line), {"pressure_drop": 651.898647, "velocity": 0.0509295818}, 1e-7),
        ("water in a rough pipe", case(pipe | dict(d=g(0.1, "m"), e=g(0.1, "mm"), rho=g(1000, "kg/m^3"), mu=g(0.001, "Pa*s"), q=g(7.85398163, "L/s")), line),
         {"friction": 0.0222, "reynolds": 1e5}, 5e-3),
        ("basin with no way out", case(pond, pool()), {"highest_level": 1.0, "freeboard": 2.0, "inflow_volume": 1000}, 1e-6),
        ("weir running steady", case(pond | dict(q=g(2, "m^3/s"), t=g(20000, "s")), pool(w=dict(kind="weir", c="c", length="b", level="lip"))),
         {"highest_level": 1.44226, "peak_outflow": 2.0}, 1e-4),
        ("orifice running steady", case(pond | dict(q=g(0.5, "m^3/s"), t=g(40000, "s"), k=g(0.6, "1"), o=g(0.2, "m^2")), pool(w=dict(kind="orifice", c="k", area="o", level="0"))),
         {"highest_level": 0.884865, "peak_outflow": 0.5}, 1e-3),
    ]
    shell = dict(r=g(0.1, "m"), t=g(0.1, "m"), E=g(200, "GPa"), nu=g(0.3, "1"), p=g(100, "MPa"), v=g(100, "kPa"))
    can = lambda form, way="inside", p="p": dict(s=dict(kind="vessel", shape=form, inside_radius="r", wall="t", E="E", poisson="nu", loads=[{"case": "D", way: p}]))  # noqa: E731
    out += [
        ("thick cylinder", case(shell, can("cylinder")), {"hoop": 166.6666667e6, "von_mises": 230.9401077e6}, 1e-9),
        ("thick sphere", case(shell, can("sphere")), {"hoop": 71.42857143e6}, 1e-9),
        ("thin tube under vacuum", case(shell | dict(r=g(1, "m"), t=g(10, "mm")), can("cylinder", "outside", "v")), {"collapse": 1.84744}, 1e-4),
    ]
    # 200 A at 0.9 over 100 m of 0.2 and 0.1 ohm/km: sqrt 3 * 200 * (0.02 * 0.9 + 0.01 * 0.435890) / 480.
    cable = dict(V=g(480, "V"), l=g(100, "m"), r=g(0.2, "ohm/km"), x=g(0.1, "ohm/km"), pf=g(0.9, "1"), amp=g(300, "A"), hot=g(0.8, "1"), i=g(200, "A"), br=g(225, "A"), sc=g(20, "kA"))
    wire = dict(s=dict(kind="feeder", voltage="V", phases=3, length="l", resistance="r", reactance="x", power_factor="pf", ampacity="amp", sets=1, derate=["hot"],
                       breaker="br", source_fault="sc", loads=[dict(case="D", current="i")]))
    out += [
        ("three-phase feeder", case(cable, wire), {"voltage_drop": 0.0161361, "loading": 0.8333333, "losses": 2400, "breaker_over_cable": 0.9375, "end_fault": 8902.05}, 1e-5),
        ("single-phase branch", case(cable | dict(V=g(120, "V"), pf=g(1, "1"), i=g(10, "A"), l=g(30, "m"), r=g(5.2, "ohm/km"), x=g(0, "ohm/km")),
            dict(s={**wire["s"], "phases": 1})), {"voltage_drop": 0.026, "losses": 31.2}, 1e-9),
        ("feeder given its power", case(cable | dict(p=g(149.6492, "kW")), dict(s={**wire["s"], "loads": [dict(case="D", power="p")]})), {"current": 200}, 1e-5),
        # 0.125 + 0.05 / 0.05 + 0.2 / 0.8 + 0.05 = 1.425 m2 K / W across 30 K
        ("wall in winter", case(dict(hi=g(8, "W/m^2/K"), ho=g(20, "W/m^2/K"), t1=g(50, "mm"), k1=g(0.05, "W/m/K"), t2=g(200, "mm"), k2=g(0.8, "W/m/K"), a=g(20, "degC"), b=g(14, "degF")),
            dict(s=dict(kind="wall", inside_film="hi", outside_film="ho", layers=[dict(thickness="t1", conductivity="k1"), dict(thickness="t2", conductivity="k2")],
                        loads=[dict(case="D", inside="a", outside="b")]))), {"flux": 21.0526316, "inside_face": 290.5184211, "face1": 269.4657895}, 1e-8),
        # 1 MW into 40 L/s of water at 4186 J/kg/K; 20 m3 of store from 7 to 15 degC
        ("chilled water plant", case(dict(c=g(600, "kW"), t=g(7, "degC"), f=g(40, "L/s"), rho=g(1000, "kg/m^3"), cp=g(4186, "J/kg/K"), q=g(1, "MW"), m=g(83.72, "MJ/K"), up=g(15, "degC")),
            dict(s=dict(kind="cooling", units=dict(a="c", b="c", c="c"), supply="t", flow="f", density="rho", specific_heat="cp", store="m", ceiling="up", loads=[dict(case="D", heat="q")]))),
            {"loading": 0.5555556, "rise": 5.9722886, "ride_through": 669.76}, 1e-6),
        # 1000 * 9.81 * 10 * 15 / 0.012, the ring at 5 m: half the head on 8 mm
        ("tank full of water", case(dict(r=g(15, "m"), h=g(10, "m"), gr=g(9.81, "m/s^2"), rho=g(1000, "kg/m^3"), t1=g(12, "mm"), t2=g(8, "mm"), W=g(900, "kN"), M=g(5.4, "MN*m")),
            dict(s=dict(kind="tank", radius="r", height="h", gravity="gr", empty_weight="W", rings=dict(low=dict(bottom="0", wall="t1"), high=dict(bottom="h/2", wall="t2")),
                        loads=[dict(case="D", level="h", density="rho", overturning="M")]))),
            {"low.hoop": 122.625e6, "high.hoop": 91.96875e6, "low.hoop_one_foot": 118.88739e6, "overturning": 0.4}, 1e-7),
    ]
    return out


def whole():
    """A canopy that passes everything: the one the wrong ones are made from."""
    givens = dict(STEEL, L=g(6, "m", plus=0.05, minus=0.05), snow=g(6, "kN/m"), wind=g(7, "kN/m"), fy=g(235, "MPa"), k=g(0.9, "1"), deep=g(25, "mm"),
                  g1=g(1.2, "1"), g2=g(1.6, "1"), up=g(0.9, "1"), hold=g(25, "kN"), near=g(5, "%"))
    s = beam(dict(a=["x", "y", "turn"], b=["y"]), loads=[dict(case=c, member="m", wy=w) for c, w in (("D", "-w"), ("S", "-snow"), ("W", "wind"))])
    return case(givens, s, [dict(name="dead and snow", factors=dict(D="g1", S="g2", W=0), event=dict(kind="snow", level="50 year", source=DOC)),
                            dict(name="storm uplift", factors=dict(D="up", S=0, W="g2"), event=dict(kind="wind", level="700 year", source=DOC)),
                            dict(name="service", factors=dict(D="1", S="1", W=0))],
                [dict(id="strength", quantity="s.m.stress", most="k*fy", source=DOC, estimate=dict(value="(g1*w+g2*snow)*L*L/8/S", scenario="dead and snow", by="hand", within="near")),
                 dict(id="stiffness", quantity="s.m.sag", most="deep", source=DOC, estimate=dict(value="(w+snow)*L*L*L*L/(185*E*I)", scenario="service", by="hand", within="near")),
                 dict(id="anchor", quantity="s.b.uplift", most="hold", source=DOC, estimate=dict(value="3*(g2*wind-up*w)*L/8", scenario="storm uplift", by="hand", within="near"))],
                derived={}, required_events=["snow", "wind"])


def wrong():
    """(name, case or bytes, verdict, exact fail codes, exact review codes)."""
    out = [("good canopy", whole(), "pass", [], [])]

    def add(name, want, fails, reviews, change, base=None):
        c = copy.deepcopy(base or whole())
        change(c)
        out.append((name, c, want, sorted(fails), sorted(reviews)))

    def put(c, name, **k):
        c["givens"][name].update(k)
    add("snow a little too heavy", "fail", ["limit_missed"], [], lambda c: put(c, "snow", value=8))
    # 23.264 kN/m on 6 m gives 209.4 MPa of the 211.5 allowed; on 6.05 m it gives 212.9.
    add("fails only at the long end of the tolerance", "fail", ["limit_missed"], [], lambda c: put(c, "snow", value=7.04))
    add("the same with no tolerance", "pass", [], [], lambda c: (put(c, "snow", value=7.04), put(c, "L", plus=0, minus=0)))
    add("limit met to the last digit", "pass", [], [], lambda c: (put(c, "L", plus=0, minus=0), put(c, "snow", value=0), put(c, "g1", value=1), put(c, "k", value=1), put(c, "fy", value=90)))
    add("limit missed by a thousandth", "fail", ["limit_missed"], [], lambda c: (put(c, "L", plus=0, minus=0), put(c, "snow", value=0), put(c, "g1", value=1), put(c, "k", value=1), put(c, "fy", value=89.91)))
    add("bolts too weak for the uplift", "fail", ["limit_missed"], [], lambda c: put(c, "hold", value=4))
    add("one support lost, no other way to stand", "fail", ["unstable"], [], lambda c: c["scenarios"].append(dict(name="lost a", factors=dict(D="1", S=0, W=0), remove=["s.support.a"])))
    add("one support lost, stands but too weak", "fail", ["limit_missed"], [], lambda c: c["scenarios"].append(dict(name="lost b", factors=dict(D="1", S=0, W=0), remove=["s.support.b"])))
    add("a member lost with its load", "fail", ["unstable"], ["load_left_with_member"], lambda c: c["scenarios"].append(dict(name="lost m", factors=dict(D="1", S=0, W=0), remove=["s.member.m"])))
    add("wrong model, seen by the estimate", "review", [], ["estimate_disagrees"], lambda c: c["systems"]["s"]["supports"].update(b=["x", "y", "turn"]))
    add("estimate allowed to be far off", "review", [], ["estimate_disagrees"], lambda c: put(c, "near", value=60))
    add("no estimate", "review", [], ["no_estimate"], lambda c: c["limits"][0].pop("estimate"))
    add("a given without its source", "review", [], ["given_without_source"], lambda c: c["givens"]["snow"].pop("source"))
    add("a source that is no source", "review", [], ["given_without_source"], lambda c: put(c, "snow", source=None))
    add("an estimate by nobody", "review", [], ["no_estimate"], lambda c: c["limits"][0]["estimate"].update(by="1"))
    refuse = lambda name, change: add(name, "review", [], ["case_refused"], change)  # noqa: E731
    refuse("nothing said of the storms", lambda c: c.pop("required_events"))
    add("a limit without its source", "review", [], ["limit_without_source"], lambda c: c["limits"][1].pop("source"))
    add("a factor from nowhere", "review", [], ["number_without_source"], lambda c: c["scenarios"][2]["factors"].update(D="1.05"))
    add("a load forgotten in one scenario", "review", [], ["load_left_out"], lambda c: c["scenarios"][2]["factors"].pop("W"))
    add("the flood was never worked", "review", [], ["event_not_worked"], lambda c: c["required_events"].append("flood"))
    add("a storm of no stated size", "review", [], ["event_without_level"], lambda c: c["scenarios"][1]["event"].pop("level"))
    add("a quantity nobody has", "review", [], ["not_measured"], lambda c: c["limits"][2].update(quantity="s.b.twist"))
    refuse("load in the wrong units", lambda c: put(c, "snow", unit="kN"))
    refuse("limit in the wrong units", lambda c: c["limits"][0].update(most="deep"))
    refuse("unknown unit", lambda c: put(c, "snow", unit="stone/m"))
    refuse("a rule the bench does not know", lambda c: c["limits"][0].update(fatigue=1))
    refuse("a load key the bench does not know", lambda c: c["systems"]["s"]["loads"][0].update(gust="w"))
    refuse("a load with a slip in its name", lambda c: c["scenarios"][0]["factors"].update(Snow="g2"))
    refuse("a part that is not there is lost", lambda c: c["scenarios"][2].update(remove=["s.support.q"]))
    refuse("a formula that calls code", lambda c: c["systems"]["s"]["loads"][0].update(wy="__import__('os').getcwd()"))
    refuse("a scenario given twice", lambda c: c["scenarios"].append(c["scenarios"][0]))
    refuse("a tolerance below zero", lambda c: put(c, "L", plus=-0.05))
    refuse("a length added to a load", lambda c: c["derived"].update(z="w+L"))
    add("a beam that bends out of small movement", "fail", ["limit_missed"], ["moves_too_far"], lambda c: put(c, "I", value=80))
    refuse("division by zero", lambda c: c["derived"].update(z="w/(L-L)"))
    add("too many tolerances", "review", [], ["too_many_tolerances"], lambda c: [put(c, n, plus=0.0001) for n in ("w", "snow", "wind", "fy", "deep", "hold", "E")])
    out += [("not JSON", b"{", "review", [], ["case_refused"]), ("a key given twice", b'{"schema": 1, "schema": 2}', "review", [], ["case_refused"]),
            ("not a number", b'{"schema": NaN}', "review", [], ["case_refused"]), ("nothing", b"", "review", [], ["case_refused"])]
    # Four bars joined by hinges: nothing stops them from folding, at whatever slope they stand.
    bars = dict(E=g(200, "GPa"), A=g(1000, "mm^2"), I=g(500, "cm^4"), L=g(6.1, "m"), h=g(3.7, "m"), o=g(0.33, "m"), P=g(10, "kN"), top=g(1, "m"))
    out.append(("hinged portal folds", case(bars, dict(s=frame(dict(a=["0", "0"], b=["o", "h"], c=["L", "h+o"], d=["L+o", "0"]),
        {n: dict(ends=e, E="E", A="A") for n, e in (("left", ["a", "b"]), ("beam", ["b", "c"]), ("right", ["c", "d"]))}, dict(a=["x", "y"], d=["x", "y"]),
        [dict(case="D", node="b", fx="P")])), limits=[dict(id="drift", quantity="s.b.drift", most="top", source=DOC, estimate=dict(value="top", scenario="all", by="hand"))]),
        "fail", ["unstable"], ["not_measured"]))
    # The other systems, one bad day each, from the cases with known answers.
    known = {n: c for n, c, _, _ in answers()}

    def day(name, base, want, fails, reviews, quantity, bound, value, change=lambda c: None, least=False, **estimate):
        c = copy.deepcopy(known[base])
        c["givens"]["bound"], c["givens"]["hand"] = bound, value
        c["limits"] = [{"id": "limit", "quantity": "s." + quantity, "least" if least else "most": "bound", "source": DOC,
                        "estimate": dict(value="hand", scenario="all", by="hand", **estimate)}]
        change(c)
        out.append((name, c, want, sorted(fails), sorted(reviews)))
    day("footing within its bearing", "footing under load and moment", "pass", [], [], "pressure", g(150, "kPa"), g(140, "kPa"))
    day("footing over its bearing", "footing under load and moment", "fail", ["limit_missed"], [], "pressure", g(130, "kPa"), g(140, "kPa"))
    day("footing tips over", "footing under load and moment", "fail", ["overturns"], ["not_measured"], "pressure", g(150, "kPa"), g(140, "kPa"), lambda c: put(c, "M", value=950))
    day("footing lifts off", "footing under load and moment", "fail", ["lifts_off"], ["not_measured"], "pressure", g(150, "kPa"), g(140, "kPa"), lambda c: put(c, "N", value=-10))
    # Boussinesq gives 100 * 0.6463 kPa under the middle at 1.1 m, the 2:1 spread 41.6 kPa.
    day("settlement that rests on the method", "clay under a pad", "review", [], ["method_decides"], "settlement", g(10, "mm"), g(9, "mm"))
    day("settlement safe by both methods", "clay under a pad", "pass", [], [], "settlement", g(15, "mm"), g(9, "mm"))
    day("a wall line lost", "flexible roof on three walls", "fail", ["limit_missed"], [], "chord", g(60, "kN"), g(28, "kN"),
        lambda c: c["scenarios"].append(dict(name="lost", factors=dict(D="1"), remove=["s.wall.b"])))
    day("only one wall line left", "flexible roof with overhangs", "fail", ["unstable"], [], "chord", g(60, "kN"), g(28, "kN"),
        lambda c: c["scenarios"].append(dict(name="lost", factors=dict(D="1"), remove=["s.wall.a"])))
    day("pipe loses too much head", "water in a rough pipe", "fail", ["limit_missed"], [], "head_loss", g(100, "mm"), g(113, "mm"))
    day("flow neither smooth nor turbulent", "water in a rough pipe", "review", [], ["between_flows"], "velocity", g(1, "m/s"), g(0.03, "m/s"), lambda c: put(c, "q", value=0.235619449))
    day("weir keeps the freeboard", "weir running steady", "pass", [], [], "freeboard", g(1, "m"), g(1.55, "m"), least=True)
    # A sump of 1 m2 answers in far less than one of the 3,000 steps, so the level found is not to be trusted.
    day("sump too quick for the time steps", "weir running steady", "review", [], ["estimate_disagrees", "not_proved"], "highest_level", g(9, "m"), g(1.44, "m"),
        lambda c: (put(c, "a", value=1), put(c, "top", value=1000), put(c, "hand", value=1.44)), within="0.3")
    day("weir blocked", "weir running steady", "fail", ["overtops", "limit_missed"], [], "freeboard", g(1, "m"), g(1.55, "m"),
        lambda c: c["scenarios"].append(dict(name="blocked", factors=dict(D="1"), remove=["s.outlet.w"])), least=True)
    day("vessel holds its test pressure", "thick cylinder", "pass", [], [], "von_mises", g(235, "MPa"), g(231, "MPa"))
    day("vessel after corrosion", "thick cylinder", "fail", ["limit_missed"], [], "von_mises", g(235, "MPa"), g(231, "MPa"),
        lambda c: (c["givens"].update(rust=g(5, "mm")), c["systems"]["s"].update(corrosion="rust")))
    day("tube crushed by vacuum", "thin tube under vacuum", "fail", ["limit_missed"], [], "collapse", g(1, "1"), g(1.85, "1"))
    day("sphere under outside pressure", "thick sphere", "review", [], ["not_covered"], "hoop", g(200, "MPa"), g(171, "MPa"),
        lambda c: c["systems"]["s"].update(loads=[dict(case="D", outside="p")]), within="0.3")
    lose = lambda *parts: lambda c: c["scenarios"].append(dict(name="lost", factors=dict(D="1"), remove=["s." + p for p in parts]))  # noqa: E731
    day("feeder within its voltage drop", "three-phase feeder", "pass", [], [], "voltage_drop", g(3, "%"), g(1.6, "%"))
    day("feeder over its voltage drop", "three-phase feeder", "fail", ["limit_missed"], [], "voltage_drop", g(1.5, "%"), g(1.6, "%"))
    # At power factor 1 and 0.5 ohm/km the short formula gives 1.443 %, the whole triangle 1.509 %.
    day("voltage drop that rests on the method", "three-phase feeder", "review", [], ["method_decides"], "voltage_drop", g(1.47, "%"), g(1.45, "%"), lambda c: (put(c, "pf", value=1), put(c, "x", value=0.5)))
    day("cable too hot in its duct", "three-phase feeder", "fail", ["limit_missed"], [], "loading", g(1, "1"), g(1.11, "1"), lambda c: put(c, "hot", value=0.6))
    day("one of two cable sets lost", "three-phase feeder", "fail", ["limit_missed"], [], "loading", g(1, "1"), g(0.83, "1"),
        lambda c: (c["systems"]["s"].update(sets=2), put(c, "i", value=400), lose("set.one")(c)))
    day("the only cable lost", "three-phase feeder", "review", [], ["case_refused"], "loading", g(1, "1"), g(0.83, "1"), lose("set.one"))
    day("plant carries its load with a unit out", "chilled water plant", "pass", [], [], "loading", g(1, "1"), g(0.5556, "1"), lose("unit.a"))
    day("plant short with two units out", "chilled water plant", "fail", ["limit_missed"], [], "loading", g(1, "1"), g(0.5556, "1"), lose("unit.a", "unit.b"))
    day("power cut outlasts the cold store", "chilled water plant", "fail", ["limit_missed"], [], "ride_through", g(15, "min"), g(670, "s"), lose("unit.a", "unit.b", "unit.c"), least=True)
    day("wall face stays over the dew point", "wall in winter", "pass", [], [], "inside_face", g(12, "degC"), g(17.4, "degC"), least=True)
    day("wall face sweats without its insulation", "wall in winter", "fail", ["limit_missed"], [], "inside_face", g(12, "degC"), g(17.4, "degC"), lose("layer.1"), least=True)
    day("two winters at once", "wall in winter", "review", [], ["not_covered", "not_measured"], "inside_face", g(12, "degC"), g(17.4, "degC"), lambda c: c["scenarios"][0]["factors"].update(D="2"), least=True)
    day("tank plate thick enough", "tank full of water", "pass", [], [], "low.hoop", g(140, "MPa"), g(122.6, "MPa"))
    day("tank plate after corrosion", "tank full of water", "fail", ["limit_missed"], [], "low.hoop", g(140, "MPa"), g(122.6, "MPa"),
        lambda c: (c["givens"].update(rust=g(2, "mm")), c["systems"]["s"].update(corrosion="rust")), within="0.25")
    day("tank filled over its rim", "tank full of water", "fail", ["overtops"], ["not_measured"], "low.hoop", g(140, "MPa"), g(122.6, "MPa"),
        lambda c: c["systems"]["s"]["loads"][0].update(level="2*h"))
    return out


def templates():
    """Synthetic inputs for engineering_verify. Some deliberately miss a limit."""
    examples = {}
    for _, c, status, _, _ in wrong():
        if isinstance(c, dict) and status in ("pass", "fail"):
            for system in c["systems"].values():
                kind = system["kind"]
                if kind not in examples or status == "pass":
                    examples[kind] = c
    return examples
