import math
import sys
from pathlib import Path
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'eval'))
import onptq_signal as signal


class TestSignal(unittest.TestCase):
    def test_distributions(self):
        x = torch.tensor([[.75, .25], [.5, .5]], dtype=torch.double).log()
        y = x.flip(1)
        js, kl = signal.js_kl(x, y)
        self.assertAlmostEqual(js[0].item(), .75 * math.log(1.5) + .25 * math.log(.5))
        self.assertAlmostEqual(kl[0].item(), .5 * math.log(3))
        self.assertAlmostEqual(js[1].item(), 0.)
        self.assertTrue(torch.equal(js, signal.js_kl(y, x)[0]))

    def test_competitor(self):
        p = torch.tensor([[0., 4, 1], [3., 0, 1], [3., 1, 2], [1., 2, 2]])
        q = torch.tensor([[0., 1, 2], [2., 0, 1], [3., 1, 1], [1., 1, 2]])
        x = signal.local_scores(p, q, 7)
        self.assertEqual([(v['pos'], v['R'], v['C'], v['e'], v['mismatch']) for v in x],
                         [(7,1,2,4.,True), (8,0,2,1.,False), (10,1,2,1.,True)])

    def test_prefix(self):
        x = dict(prompt_token_ids=[10,11], tokens=[21,22,23,24])
        f = dict(pos=2, R=30, C=31)
        self.assertEqual(signal.prefix(x, f, 'R'), [10,11,21,22,30])
        self.assertEqual(signal.prefix(x, f, 'C'), [10,11,21,22,31])
