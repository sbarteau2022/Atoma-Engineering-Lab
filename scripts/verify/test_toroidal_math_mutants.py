#!/usr/bin/env python3
# Provenance: written in this repository for packets P6-07 and P6-08 (ONE_MIND.md
# 3.7.1), with toroidal_math_check.py; first commit d21b663. No source repository.
"""One mutant per report() of toroidal_math_check.py.

Each mutant changes a function the check calls, then runs that check.
The mutant passes only when the check's own report is a FAIL. Disabling
the check (replacing it with a function that reports nothing) makes the
mutant fail.

    python3 -m unittest scripts/verify/test_toroidal_math_mutants.py
"""
import importlib.util
import math
import unittest
from pathlib import Path

_PATH = Path(__file__).with_name("toroidal_math_check.py")
_spec = importlib.util.spec_from_file_location("toroidal_math_check", _PATH)
t = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t)


class _AlwaysZero:
    def __init__(self, *_a, **_k):
        pass

    def random(self):
        return 0.0


def _zero(*_a, **_k):
    return 0.0


def _false(*_a, **_k):
    return False


def _neg_coeffs(n):
    return [-1.0] * (n + 1)


def _signed_phi(n, theta):
    f = [0.0] * (2 * n + 1)
    f[0] = 1.0 if theta >= 0.0 else -1.0
    return f


_phi_calls = [0]


def _counting_phi(n, _theta):
    _phi_calls[0] += 1
    f = [0.0] * (2 * n + 1)
    f[0] = 1.0 if _phi_calls[0] % 2 == 0 else -1.0
    return f


def _bad_tppe():
    return [(0.0, 1.0, 1.0, 10.0, 1.0, 0.0, 0.0) for _ in range(100)]


# (check function name, report name, {name: replacement})
CASES = [
    ("check_k1", "K1 harmonic identity, n=1..32", {"k_harm": lambda n, d: 0.0}),
    ("check_k1", "K1 coefficients positive", {"coeffs": _neg_coeffs}),
    ("check_k2", "K2 minimum of the coded rank-5 kernel", {"cos": lambda _d: 0.0}),
    ("check_k3_k4", "K3 normaliser >= eps * sum(w)", {"phi_map": _signed_phi}),
    ("check_k3_k4", "K3 readout inside the hull of the values", {"phi_map": _signed_phi}),
    ("check_k3_k4", "K4 fixed state equals the direct sum", {"k_direct": lambda n, d: 0.0}),
    ("check_k3_k4", "K4 prefix causality", {"phi_map": _counting_phi}),
    ("check_k5", "K5 half-height width 2 acos(2^(-1/2n))", {"k_direct": lambda n, d: 0.0}),
    ("check_k6", "K6 sandwich by the von Mises (softmax on the circle) kernel", {"k6_point_ok": _false}),
    ("check_l1", "L1 resonant drive: radius after k turns = pi k F / w0^2", {"resonant_radius": lambda *a: 0.0}),
    ("check_l1", "L1 detuned drive stays bounded (no lift)", {"detuned_ok": _false}),
    ("check_l1", "L1 damped resonance saturates at F/(gamma w0)", {"damped_radius": lambda *a: 1.0e9}),
    ("check_l2", "L2 octave (2:1) pump: rapidity lift per turn = pi e / 2", {"pump_gain": lambda _e: 1.0e9}),
    ("check_l2", "L2 threshold e = 2 gamma / w0 (= 0.10 here)", {"pump_threshold": lambda *a: 1.0}),
    ("check_l3", "L3 closed form of a_{w+1} = g a_w + c", {"l3_closed": lambda *a: 1.0e9}),
    ("check_l3", "L3 derived law against the coded mixture (fit residual, reported only)", {"l3_fit_ok": _false}),
    ("check_l6", "L6 the ratio of consecutive lifts gives the collapse ahead of time", {"affine": lambda a, g, c: a * 1.2}),
    ("check_l6", "L6 a sustained spiral has lift ratio >= 1", {"affine": lambda a, g, c: a * 0.5}),
    ("check_w1", "W1 TPPE recurrence with the pinned constants", {"tppe_run": _bad_tppe}),
    ("check_w1", "W1 TPPE phases are locked 2:1 for the whole epoch", {"tppe_run": _bad_tppe}),
    ("check_w1", "W1 the same map as a circle map", {"circle_map_ok": _false}),
    ("check_w1", "W1 the ratio hovers about 2:1 and the phase samples coarsely", {"hover_ok": _false}),
    ("check_w1", "W4 a rising radius keeps every position distinct at a locked ratio", {"tppe_run": _bad_tppe}),
    ("check_w2", "W2 golden rotation: at most 3 gap sizes, largest/smallest bounded", {"gaps": lambda *a: [1.0, 100.0]}),
    ("check_w2", "W2 a 2:1 rotation closes", {"half_turn": lambda: 0.3}),
    ("check_w2", "W2 golden ratio is the hardest to approximate by fractions", {"tail_best": lambda alpha, Q: 0.0}),
    ("check_g", "G1 upper sheet and Poincare radius", {"math.cosh": lambda _u: 0.0}),
    ("check_g", "G2 the floor() in the runtime makes a staircase", {"math.floor": lambda _x: 0.0}),
    ("check_d", "D1 Hurwitz constant is a tail limit, not an infimum over n >= 1", {"sqrt": lambda _x: 4.0}),
    ("check_d", "D2 retention product and the stages needed for a 1e7 ratio", {"d2_ok": _false}),
    ("check_d", "D3 phi-decay with a learned timescale is exponential decay", {"exp": lambda _x: 0.0}),
    ("check_d", "D4 TPPE is translation-equivariant along the locked direction only", {"sin": lambda _d: 0.0, "cos": lambda _d: 0.0}),
    ("check_d", "M1 the confidence update is the saturating regime of the one law (G = 0.9)", {"draw_success": lambda rng, p0: False}),
    ("check_e", "E1 the infimum form is maximised at the golden class, with value 1/phi^2", {"sqrt": lambda _x: 4.0}),
    ("check_e", "E2 no irrational winding keeps a permanent density elevation", {"sqrt": lambda _x: 4.0}),
    ("check_e", "E3 the suppression constant differs between the sources", {"e3_ok": _false}),
    ("check_e", "A1 the three-gap mask is constant below offset 233", {"a1_ok": _false}),
    ("check_e", "A2 TPPE meets the Atlas paper's sampling gate for 100 positions", {"a2_ok": _false}),
    ("check_t", "T1 the 2026-10-31 TPE step locks 1:1, not 2:1", {"sin": lambda _d: 0.0}),
    ("check_t", "T2 with drive_mod = 0 the amplitude is the turn count", {"t2_ok": _false}),
    ("check_f", "F1 a contracting clock holds: hover width = disturbance / sqrt(1 - r^2)", {"sqrt": lambda _x: 1.0}),
    ("check_f", "F2 an uncoupled constant step cannot hold: phase error grows as sqrt(steps)", {"sqrt": lambda _x: 1.0}),
    ("check_f", "F3 with no surprise retired the lift is lost; holding it needs gain >= 1/(1 - rho)", {"unfed": lambda a, rho, c: a}),
    ("check_h", "H1 two-oscillator kernel is a valid weight only at the 2:1 lock", {"cos": lambda _d: 0.0}),
    ("check_p", "P1 uniform leak with a floor: lifetime = ln(a0/floor)/(-ln(1-rho)), ordered by initial surprise", {"log": lambda _x: 5.0}),
    ("check_p", "P2 a recall that retires surprise extends the lifetime by s/(-ln(1-rho))", {"log": lambda _x: 5.0}),
    ("check_p", "P3 bounded free energy alone stalls the amplitude; decay needs rho > 0", {"exp": lambda _x: 2.0}),
    ("check_p", "P4 only a scalar decay commutes with rotation; a non-scalar one reorders memories", {"cos": lambda _d: 0.0, "sin": lambda _d: 0.0}),
    ("check_x", "X1 the threshold rule is a bounded sawtooth, not the Fibonacci recursion", {"saw": lambda a, amax, delta, eps: a + 1.0}),
    ("check_x", "X2 closest-return times of the golden rotation are the Fibonacci numbers", {"sqrt": lambda _x: 4.0}),
    ("check_x", "X3 crossing as a shift of log-amplitude with the count kept loses nothing; a reset does", {"log_shift": lambda u, supply, octave: (0.0, 0)}),
    ("check_x", "X4 under a leak the threshold is reached only if c/(1-G) > Amax", {"recur": lambda a, G, c: a}),
    ("check_x", "X5 the lemniscate is the plane shadow of the 2:1 lock, and it is a periodic orbit", {"sin": lambda _d: 0.0}),
    ("check_x", "X6 absorption plus a uniform leak drops what the model has learned to predict and keeps what it cannot", {"exp": lambda _x: 1.0}),
]


class Mutants(unittest.TestCase):
    def _catch(self, check_name, report_name, patches):
        saved = {}
        math_saved = {}
        t.FAILS.clear()
        for name, fn in patches.items():
            if name.startswith("math."):
                attr = name.split(".", 1)[1]
                math_saved[attr] = getattr(math, attr)
                setattr(math, attr, fn)
            elif name.startswith("random."):
                attr = name.split(".", 1)[1]
                math_saved["random." + attr] = getattr(t.random, attr)
                setattr(t.random, attr, fn)
            else:
                saved[name] = getattr(t, name)
                setattr(t, name, fn)
        try:
            getattr(t, check_name)()
        finally:
            for name, fn in saved.items():
                setattr(t, name, fn)
            for attr, fn in math_saved.items():
                if attr.startswith("random."):
                    setattr(t.random, attr.split(".", 1)[1], fn)
                else:
                    setattr(math, attr, fn)
        self.assertIn(report_name, t.FAILS)

    def test_mutants_are_one_per_report(self):
        self.assertEqual(len(CASES), 54)
        self.assertEqual(len({name for _, name, _ in CASES}), 54)

    def test_each_mutant_is_caught_by_its_check(self):
        for check_name, report_name, patches in CASES:
            with self.subTest(report=report_name):
                self._catch(check_name, report_name, patches)

    def test_each_mutant_fails_when_its_check_is_disabled(self):
        for check_name, report_name, patches in CASES:
            saved = getattr(t, check_name)
            setattr(t, check_name, lambda: None)
            try:
                with self.assertRaises(AssertionError, msg=report_name):
                    self._catch(check_name, report_name, patches)
            finally:
                setattr(t, check_name, saved)


if __name__ == "__main__":
    unittest.main()
