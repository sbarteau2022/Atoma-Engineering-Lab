#!/usr/bin/env python3
# Provenance: written in this repository, 2026-12-26 (PR-CIRC-2). Made-up counts, no recorded reply.
"""One made-up set of ten sessions on each side of every line circ2_read.py decides."""
import pathlib, sys, unittest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import circ2_read as c


def sessions(own, other, alone=1000, refused=0, atom="aa"):
    """Every session: `alone` steps on its own text, `own(task)` with its task's run, `other` with the rest."""
    out = {}
    for task, pair in c.PAIRS.items():
        for arm, q in enumerate(pair):
            rows = ["record head=00"]
            stores = {p[1 - arm]: (own(task) if t == task else other) for t, p in c.PAIRS.items()}
            rows += [f"with store={r} sha256=00 atoms=1 tokens=9" for r in stores]
            rows += ["skip seq=9 why=status:500"]
            rows += [f"skip seq={90 + i} why=not_forceable:x y=z" for i in range(refused)]
            for i in range(19):
                rows += [f"exchange seq={i} prompt=5 reply=100", f"self seq={i} steps={alone if i == 0 else 0} accepted=0"]
                for r, b in stores.items():
                    rows += [f"store seq={i} store={r} steps=9 accepted=3", f"both seq={i} store={r} steps={b if i == 0 else 0}"]
            rows += [f"source seq=0 store={r} atom={atom} accepted=3" for r in stores]
            out[q] = "\n".join(rows)
    return out


ATOMS = {q: {"aa"} for p in c.PAIRS.values() for q in p}


def verdict(name, *a, **k):
    return next(x for x in c.decide(sessions(*a, **k), ATOMS) if x.startswith(name)).split(":")[0].split()[-1]


class Lines(unittest.TestCase):
    def test_p1(self):
        self.assertEqual(verdict("P1", lambda t: 980, 990), "HOLDS")
        self.assertEqual(verdict("P1", lambda t: 990, 990), "FALSIFIED")
        self.assertEqual(verdict("P1", lambda t: 990 if t == "decode" else 900, 990), "OPEN")
        self.assertEqual(verdict("P1", lambda t: 989 if t == "decode" else 900, 990), "HOLDS")
        self.assertEqual(verdict("P1", lambda t: 900 if t == "decode" else 999, 950), "FALSIFIED")

    def test_p3(self):
        self.assertEqual(verdict("P3", lambda t: 990, 995), "HOLDS")
        self.assertEqual(verdict("P3", lambda t: 991, 995), "FALSIFIED")
        # Text any store holds saves as much: not learned on the task.
        self.assertEqual(verdict("P3", lambda t: 900, 900), "FALSIFIED")
        self.assertEqual(verdict("P3", lambda t: 900, 901), "HOLDS")

    def test_p2(self):
        self.assertEqual(verdict("P2", lambda t: 900, 990), "HOLDS")
        self.assertEqual(verdict("P2", lambda t: 900, 990, atom="bb"), "FALSIFIED")

    def test_void(self):
        c.decide(sessions(lambda t: 900, 990, refused=1), ATOMS)  # 1 of 20
        for bad in (sessions(lambda t: 900, 990, refused=2), {k: v for k, v in sessions(lambda t: 1, 1).items() if k != "s007"},
                    {k: v.replace("store=s001", "store=s002") for k, v in sessions(lambda t: 1, 1).items()}):
            with self.assertRaises(c.Void):
                c.decide(bad, ATOMS)


if __name__ == "__main__":
    unittest.main()
