import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts/eval"))
from m1_topk_score import decode, grouped, summarize


class TestTopKScore(unittest.TestCase):
    def test_bf16_bits(self):
        a = np.array([[0x3f80, 0xc000, 0]], dtype=np.uint16)
        np.testing.assert_array_equal(decode(a), [[1., -2., 0.]])
        with self.assertRaises(ValueError):
            decode(a.astype(float))

    def test_tie_uses_lower_id_and_bf16_support(self):
        p = np.array([[.4, .4, .2]])
        q = np.array([[.1, .6, .3]])
        x = grouped(np.log(p), np.log(q), (1, 2))
        self.assertAlmostEqual(x["1"][0], .4*np.log(4)+.6*np.log(.6/.9))
        self.assertAlmostEqual(x["2"][0], (p*np.log(p/q)).sum())
        self.assertAlmostEqual(x["full"][0], x["2"][0])

    def test_tail_loss(self):
        p = np.log([[.6, .3, .1]])
        q = np.log([[.6, .1, .3]])
        x = grouped(p, q, (1, 2))
        self.assertAlmostEqual(x["1"][0], 0)
        self.assertAlmostEqual(x["full"][0], .2*np.log(3))

    def test_extreme_and_bad_inputs(self):
        a = np.array([[0., -1000., -2000.]])
        self.assertEqual(grouped(a, a, (1,))["1"][0], 0.)
        self.assertAlmostEqual(grouped(a, -a, (1,))["full"][0], 2000.)
        for bad in (a[:, :1], a*np.nan):
            with self.assertRaises(ValueError):
                grouped(a, bad, (1,))

    def test_ratio_of_sums(self):
        rows = [{"kl": {"full": f, "8": 0., "32": 0., "128": k, "512": f}}
                for f, k in [(1., 0.), (3., 3.)]]
        self.assertEqual(summarize(rows)["retained"]["128"], .75)
