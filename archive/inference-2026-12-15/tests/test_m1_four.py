import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts/eval"))
from verify_m1_four import pair_stats, relation, holm_adjust


def synthetic(a, b, delivered):
    return dict(behavior=[[i < delivered, i+3, False, False] for i in range(64)],
                scores=[dict(problem_id=str(i), level=4 if i<7 else 5, n=i+1,
                             kl=[a]*(i+1), full_kl=[b]*(i+1)) for i in range(16)])


class TestFour(unittest.TestCase):
    def test_both_scores_and_unequal_strata(self):
        data={"cot":synthetic(.1,.4,50), "wiki":synthetic(.2,.3,20)}
        result=pair_stats("cot","wiki",data)
        self.assertEqual(result["kl"]["point_relation"],"consistent")
        self.assertEqual(result["full_kl"]["point_relation"],"reverse")
        self.assertTrue(result["kl"]["decided"])
        self.assertAlmostEqual(result["kl"]["ci95"][0],-.1)
        self.assertAlmostEqual(result["full_kl"]["ci95"][1],.1)
        self.assertEqual(result["mcnemar"]["a_only"],30)
        self.assertEqual(result["mcnemar"]["p"],2**-29)
        self.assertEqual(len(result["kl"]["leave_one_out"]),16)

    def test_tie_and_holm(self):
        self.assertEqual(relation(0.,.2),"tie")
        self.assertEqual(relation(-.2,0.),"tie")
        self.assertEqual(holm_adjust([.375,.001]),[.375,.002])
        self.assertEqual(holm_adjust([.03,.04]),[.06,.06])
