# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
import unittest
from types import SimpleNamespace

import torch

from model import WINDOW, Memory, Model, rotation
from run import ARMS, V, evaluate, examples


class Pilot(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(8)
        self.net = Model(V, "rope", 16, 4).eval()
        self.args = SimpleNamespace(fraction=0.6, price=-1e6, audit_every=1)
        self.sessions = [("c2", 1, [1, 2] * 18)]
        self.arms = {a[0]: a for a in ARMS}

    def test_causality(self):
        other = [("c2", 1, [1, 2] * 8 + [3] * 20)]
        for a, b in zip(list(examples(self.sessions))[:16], list(examples(other))[:16]):
            self.assertEqual(a[0], b[0])
            self.assertTrue(torch.equal(a[1], b[1]))
        for kind in ["rope", "tppe"]:
            net = Model(V, kind, 16)
            x = torch.ones(2, WINDOW, dtype=torch.long)
            x[1, -1] = 3
            h = net.embedding(x)
            for block in net.blocks:
                h = block(h)
                torch.testing.assert_close(h[0, :-1], h[1, :-1])

    def test_capacity_reset_and_signed_credit(self):
        m = Memory(V, 2)
        m.observe([1], 2)
        base = m.read([1])[1, 2]
        m.credit([1], 1, 1.0)
        self.assertGreater(m.read([1])[1, 2], base)
        m.credit([1], 1, -2.0)
        self.assertLess(m.read([1])[1, 2], base)
        m.reset_session()
        self.assertEqual(m.read([1])[0].sum(), 0)
        self.assertGreater(m.read([1])[1].sum(), 0)
        for i in range(5):
            m.observe([i], i)
        self.assertTrue(all(len(rows) <= 2 for rows in m.rows))
        self.assertGreater(m.evicted, 0)

    def test_actual_block_calls_and_credit_cost(self):
        calls = []
        for b in self.net.blocks:
            b.register_forward_hook(lambda *args: calls.append(1))
        for name in ("A", "B", "D", "shallow"):
            calls.clear()
            self.args.price = 1e6 if name == "D" else -1e6
            row = evaluate(self.net, self.sessions, self.arms[name], self.args)[0]
            self.assertEqual(len(calls), row["blocks"])
            if name == "D":
                self.assertGreater(row["audit_blocks"], 0)
            if name != "A":
                self.assertLessEqual(row["blocks"], int(row["count"] * 2.8))
        self.args.fraction = 0
        r = evaluate(self.net, self.sessions, self.arms["D"], self.args)[0]
        self.assertEqual(r["count"], r["blocks"])

    def test_periodic_quota(self):
        for q in [0, 1, 10, 21]:
            r = evaluate(
                self.net,
                self.sessions,
                self.arms["periodic"],
                self.args,
                {("c2", 1): q},
            )[0]
            self.assertEqual(r["blocks"], 35 + 3 * q)

    def test_positions(self):
        c, s = rotation(WINDOW, 8, "tppe")
        self.assertAlmostEqual(float(torch.atan2(s[1, 0], c[1, 0])), 0.1)
        self.assertAlmostEqual(float(torch.atan2(s[1, 1], c[1, 1])), 0.05)
        torch.testing.assert_close(c[0], torch.ones(4))

    def test_gate_gradients(self):
        loss = self.net(
            torch.ones(3, WINDOW, dtype=torch.long),
            torch.ones(3, 3, V),
            torch.tensor([0, 1, 2]),
        )
        loss.backward()
        for layer in [self.net.route[1], self.net.read, self.net.blocks[-1].proj]:
            self.assertGreater(layer.weight.grad.norm(), 0)


if __name__ == "__main__":
    unittest.main()
