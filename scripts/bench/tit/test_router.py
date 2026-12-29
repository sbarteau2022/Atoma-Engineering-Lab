# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
import unittest

import torch

from cloud import DEPTH, VOCAB
from model import Model
from router import admit, calibrate, evaluate_route


class Routing(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        self.net = Model(VOCAB, "rope", 16, DEPTH).eval()
        self.ids = [1, 2, 3, 4] * 8
        self.coeff = calibrate(self.net, [("train", 1, self.ids)])

    def test_count_and_quota(self):
        calls = []
        for block in self.net.blocks:
            block.register_forward_hook(lambda *args: calls.append(1))
        for mode in ("calibrated", "gate"):
            calls.clear()
            obs = evaluate_route(self.net, self.ids, mode, self.coeff, -100.0, 0.6)
            self.assertEqual(len(calls), obs["blocks"])
            baseline = evaluate_route(
                self.net,
                self.ids,
                "periodic",
                self.coeff,
                0.0,
                0.6,
                len(obs["positions"]),
            )
            self.assertEqual(obs["blocks"], baseline["blocks"])
            self.assertEqual(len(obs["positions"]), 18)

    def test_no_future_target_in_exit(self):
        a = evaluate_route(self.net, self.ids, "calibrated", self.coeff, 0.01, 0.6)
        b = evaluate_route(
            self.net, self.ids[:-1] + [9], "calibrated", self.coeff, 0.01, 0.6
        )
        self.assertEqual(a["positions"], b["positions"])
        self.assertNotEqual(a["loss"], b["loss"])

    def test_no_credit_or_insufficient_gain(self):
        self.assertFalse(admit(1, 0, 1.0, 0.01, 0.6))
        self.assertFalse(admit(10, 0, 0.01, 0.01, 0.6))
        self.assertFalse(admit(10, 0, 10.0, 0.01, 0.0))
        self.assertTrue(admit(2, 0, 0.02, 0.01, 0.6))
