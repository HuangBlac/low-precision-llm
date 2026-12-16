import unittest
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/eval"))
from m1_cpu_smoke import scores


class TestM1(unittest.TestCase):
    def test_reference_support_and_tail(self):
        p = torch.tensor([[.6, .3, .1]], dtype=torch.float64)
        q = torch.tensor([[.2, .1, .7]], dtype=torch.float64)
        small, full = scores(p.log(), q.log(), k=1)
        expected = .6 * torch.log(torch.tensor(3.)) + .4 * torch.log(torch.tensor(.5))
        self.assertAlmostEqual(small.item(), expected.item(), places=6)
        self.assertAlmostEqual(full.item(), (p * (p/q).log()).sum().item())
        self.assertLess(small.item(), full.item())

    def test_self_and_extreme_logits(self):
        p = torch.arange(130).double().reshape(1, -1) * 100
        self.assertEqual(scores(p, p)[0].item(), 0.)
        a, b = scores(p, p.flip(-1))
        self.assertTrue(torch.isfinite(a).all() and (a <= b + 1e-8).all())

    def test_misaligned(self):
        with self.assertRaises(ValueError):
            scores(torch.zeros(3, 150), torch.zeros(2, 150))
