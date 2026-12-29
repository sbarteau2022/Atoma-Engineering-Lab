import unittest
from itertools import product

import torch

from audit import Budget, replay, select
from cloud import VOCAB, Model
from marginal import WIDTH, heads, inputs, rank_loss


class Marginal(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(29)

    def test_all_prefixes_and_forced_completion(self):
        for n in range(1, 9):
            for pct in (0, 1, 25, 40, 60, 80, 99, 100):
                for seq in product((0.0, 1.0), repeat=n):
                    b = Budget(n, pct)
                    for t, v in enumerate(seq, 1):
                        b.take(v)
                        self.assertLessEqual(b.used, t * pct // 100)
                    self.assertEqual(b.used, n * pct // 100)
        for bad in [float("nan"), -1, 1.01]:
            with self.assertRaises(ValueError):
                Budget(10, 60).take(bad)

    def test_preference_and_ties(self):
        gain = torch.tensor([0.4, -0.1, 0.8])
        self.assertLess(rank_loss(gain, gain), rank_loss(-gain, gain))
        self.assertEqual(rank_loss(gain, torch.ones(3)), 0.0)

    def test_no_gradient_from_auxiliary_loss(self):
        net = Model(VOCAB, "rope", WIDTH)
        x = torch.randint(VOCAB, (8, 12))
        loss, h, early, deep, gain = net.paired(x, None, x[:, 0])
        self.assertFalse(any(v.requires_grad for v in (h, early, deep, gain)))
        aux = heads()
        rank_loss(aux["rank"](inputs(h, early)).flatten(), gain).backward()
        self.assertTrue(all(p.grad is None for p in net.parameters()))
        self.assertGreater(aux["rank"][0].weight.grad.norm(), 0.0)
        loss.backward()
        self.assertGreater(net.route[1].weight.grad.norm(), 0.0)

    def test_future_mutation_and_physical_count(self):
        net = Model(VOCAB, "rope", WIDTH).eval()
        calls = [0] * 4

        def count(i):
            def hook(*_):
                calls[i] += 1

            return hook

        for i, block in enumerate(net.blocks):
            block.register_forward_hook(count(i))
        ids = list(range(33))
        head = heads()["value"]
        ref = [i / 100 for i in range(-40, 41)]
        pos, _ = replay(net, head, ids, ref, 60)
        self.assertEqual(calls, [32, 19, 19, 19])
        changed, _ = replay(net, head, ids[:16] + [301] * 17, ref, 60)
        self.assertEqual([i for i in pos if i < 16], [i for i in changed if i < 16])
        self.assertEqual(select([0] * 10, [0] * 10, 60), list(range(4, 10)))

    def test_calibration_and_test_labels_do_not_affect_training(self):
        from unittest.mock import patch

        from marginal import HOLDOUT, train

        # Small deterministic batches keep this check independent of the checkout.
        def row(i, crate, n):
            return {
                "path": f"crates/{crate}/src/{i}.rs",
                "sha256": str(i),
                "tokens": [i] * n,
            }

        data = {
            "train": [row(i, "train", 257) for i in range(48)],
            "test": [row(48 + i, HOLDOUT[i // 3], 129) for i in range(24)],
        }

        def small(sessions):
            return (
                torch.tensor([x[:12] for _, _, x in sessions]),
                None,
                torch.tensor([x[12] for _, _, x in sessions]),
            )

        with patch("marginal.training_rows", small):
            net, aux = train(data, 17, epochs=1)
            for r in data["train"][40:] + data["test"]:
                r["tokens"][12] = 100
            other, policy = train(data, 17, epochs=1)
            for a, b in ((net, other), (aux, policy)):
                self.assertTrue(
                    all(
                        torch.equal(v, b.state_dict()[k])
                        for k, v in a.state_dict().items()
                    )
                )
