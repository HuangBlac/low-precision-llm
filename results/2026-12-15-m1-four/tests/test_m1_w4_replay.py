from pathlib import Path
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts/eval"))
from m1_w4_replay import Observation, compare_logits, scored_span


class TestReplay(unittest.TestCase):
    def test_all_boundaries(self):
        for n in [1, 2, 10, 57, 1025]:
            for t in [1, 21, 2048]:
                for size in [1, 41, 1024]:
                    seen = []
                    for offset in range(0, n+t, size):
                        pos, step, count = scored_span(offset, min(size,n+t-offset), n, t)
                        if count:
                            self.assertEqual(step, len(seen))
                            seen.extend(range(offset+pos, offset+pos+count))
                    self.assertEqual(seen, list(range(n-1,n-1+t)))

    def test_reference_selection_and_grouping(self):
        p = torch.tensor([[.4,.4,.2],[.5,.25,.25]],dtype=torch.double)
        q = torch.tensor([[.1,.6,.3],[.5,.1,.4]],dtype=torch.double)
        scores = compare_logits(p.log(),q.log(),torch.tensor([2,1]),k=1)
        torch.testing.assert_close(scores[:,1],(p*(p/q).log()).sum(1))
        self.assertAlmostEqual(float(scores[0,2]),.6)
        self.assertAlmostEqual(float(scores[0,3]),.9)
        self.assertAlmostEqual(float(scores[1,0]),0.)
        self.assertAlmostEqual(float(scores[0,5]),float(q[0,2].log()))
        self.assertGreater(float(scores[1,1]),0.)

    def test_stream_against_direct(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'ref'
            g = torch.Generator().manual_seed(174438191)
            a,b=[torch.randn(83,256,generator=g).bfloat16() for _ in range(2)]
            ids=[i % 256 for i in range(76)]
            def sim(mode, data, chunk):
                c=Observation(path,mode,7,ids,vocab=256)
                for j in range(0,len(data),chunk):
                    c.collect(data[j:j+chunk],j)
                return torch.tensor(c.finish(),dtype=torch.double)
            sim("write",a,6)
            self.assertAlmostEqual(sim("self",a,19)[:,1].abs().max().item(),0.)
            torch.testing.assert_close(sim("score",b,50),
                                       compare_logits(a[6:-1],b[6:-1],torch.tensor(ids)))
