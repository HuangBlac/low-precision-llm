import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/eval"))
import onptq_pair


def candidate(position, score, *, mismatch=False, local=1.0, kl=0.1):
    return {
        "pos": position,
        "mismatch": mismatch,
        "e": local / 2,
        "js": local / 2,
        "kl": kl,
        "a": score,
    }


def outcome_rows(
    problem_id,
    *,
    high_score,
    low_score,
    high_position,
    low_position,
    high_kl,
    low_kl,
    high_local,
    low_local,
    mismatch,
    high_outcome,
    low_outcome,
    high_tokens,
    low_tokens,
    high_unclosed=None,
    high_post_close=None,
    low_unclosed=None,
    low_post_close=None,
):
    if high_unclosed is None:
        high_unclosed = {"R": False, "C": False}
    if high_post_close is None:
        high_post_close = {"R": False, "C": False}
    if low_unclosed is None:
        low_unclosed = {"R": False, "C": False}
    if low_post_close is None:
        low_post_close = {"R": False, "C": False}
    rows = []
    for band, score, position, kl, local, outcome, tokens, unclosed, post_close in (
        ("high", high_score, high_position, high_kl, high_local, high_outcome,
         high_tokens, high_unclosed, high_post_close),
        ("low", low_score, low_position, low_kl, low_local, low_outcome,
         low_tokens, low_unclosed, low_post_close),
    ):
        reference_correct, control_correct = outcome
        for branch, correct in (("R", reference_correct), ("C", control_correct)):
            rows.append({
                "problem_id": problem_id,
                "band": band,
                "branch": branch,
                "correct_complete": correct,
                "generated_tokens": tokens[branch],
                "unclosed_truncation": unclosed[branch],
                "post_think_truncation": post_close[branch],
                "pos": position,
                "mismatch": mismatch,
                "e": local / 2,
                "js": local / 2,
                "kl": kl,
                "a": score,
            })
    return rows


def make_rows():
    specifications = [
        dict(
            problem_id="p1", high_score=4.0, low_score=3.0,
            high_position=10, low_position=110, high_kl=0.8, low_kl=0.6,
            high_local=0.75, low_local=0.375, mismatch=False,
            high_outcome=(True, False), low_outcome=(False, False),
            high_tokens={"R": 11, "C": 13}, low_tokens={"R": 15, "C": 17},
            high_unclosed={"R": True, "C": False},
            high_post_close={"R": False, "C": True},
        ),
        dict(
            problem_id="p2", high_score=3.0, low_score=2.0,
            high_position=20, low_position=120, high_kl=0.6, low_kl=0.4,
            high_local=0.5, low_local=0.25, mismatch=True,
            high_outcome=(False, True), low_outcome=(True, True),
            high_tokens={"R": 21, "C": 22}, low_tokens={"R": 23, "C": 24},
            low_unclosed={"R": False, "C": True},
        ),
        dict(
            problem_id="p3", high_score=5.0, low_score=4.0,
            high_position=30, low_position=130, high_kl=1.0, low_kl=0.8,
            high_local=1.0, low_local=0.5, mismatch=False,
            high_outcome=(True, False), low_outcome=(False, True),
            high_tokens={"R": 31, "C": 32}, low_tokens={"R": 33, "C": 34},
            low_post_close={"R": True, "C": False},
        ),
        dict(
            problem_id="p4", high_score=2.0, low_score=1.0,
            high_position=40, low_position=140, high_kl=0.4, low_kl=0.2,
            high_local=0.25, low_local=0.125, mismatch=True,
            high_outcome=(False, False), low_outcome=(False, False),
            high_tokens={"R": 41, "C": 42}, low_tokens={"R": 43, "C": 44},
        ),
    ]
    return [row for specification in specifications for row in outcome_rows(**specification)]


class TestPick(unittest.TestCase):
    def test_selects_largest_score_gap_and_returns_original_rows(self):
        rows = [
            candidate(0, 1.0, local=0.6),
            candidate(10, 5.0, mismatch=True, local=1.0),
            candidate(20, 3.0, local=0.3),
            candidate(30, 4.0, local=0.2),
            candidate(200, 10.0, local=1.0),
        ]
        high, low = onptq_pair.pick(rows)
        self.assertIs(high, rows[2])
        self.assertIs(low, rows[0])

    def test_position_boundary_and_local_risk_boundary_are_legal(self):
        rows = [candidate(0, 1.0, local=1.0), candidate(128, 2.0, local=0.5)]
        self.assertEqual(onptq_pair.pick(rows), (rows[1], rows[0]))

    def test_zero_local_risk_and_equal_scores_do_not_pair(self):
        self.assertIsNone(onptq_pair.pick([
            candidate(0, 1.0, local=0.0), candidate(1, 2.0, local=0.0),
        ]))
        self.assertIsNone(onptq_pair.pick([
            candidate(0, 1.0), candidate(1, 1.0),
        ]))
        self.assertIsNone(onptq_pair.pick([]))

    def test_tie_breaks_by_kl_then_distance_then_high_position(self):
        by_kl = [
            candidate(0, 1.0, kl=0.1), candidate(10, 3.0, kl=0.4),
            candidate(100, 2.0, mismatch=True, kl=0.2),
            candidate(110, 4.0, mismatch=True, kl=0.3),
        ]
        self.assertEqual(onptq_pair.pick(by_kl), (by_kl[3], by_kl[2]))

        by_distance = [
            candidate(0, 1.0), candidate(100, 3.0),
            candidate(200, 2.0, mismatch=True), candidate(210, 4.0, mismatch=True),
        ]
        self.assertEqual(onptq_pair.pick(by_distance), (by_distance[3], by_distance[2]))

        by_high_position = [
            candidate(0, 1.0), candidate(10, 3.0),
            candidate(100, 2.0, mismatch=True), candidate(110, 4.0, mismatch=True),
        ]
        self.assertEqual(onptq_pair.pick(by_high_position), (by_high_position[1], by_high_position[0]))

    def test_rejects_invalid_candidates(self):
        for field in ("e", "js", "kl", "a"):
            for value in (math.nan, math.inf, -1.0):
                row = candidate(0, 1.0)
                row[field] = value
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        onptq_pair.pick([row, candidate(1, 2.0)])
        with self.assertRaisesRegex(ValueError, "duplicate pos"):
            onptq_pair.pick([candidate(0, 1.0), candidate(0, 2.0)])
        for position in (-1, 1.5, True):
            with self.subTest(position=position):
                with self.assertRaises(ValueError):
                    onptq_pair.pick([candidate(position, 1.0), candidate(2, 2.0)])
        with self.assertRaises(ValueError):
            onptq_pair.pick([candidate(0, 1.0, mismatch=1), candidate(2, 2.0)])


class TestSummarize(unittest.TestCase):
    def test_metrics_bootstrap_and_json_serialization(self):
        rows = make_rows()
        result = onptq_pair.summarize(rows)
        self.assertEqual(result["n"], 4)
        self.assertEqual(result["delta"], 0.5)
        self.assertEqual(result["high_only"], 2)
        self.assertEqual(result["low_only"], 0)
        self.assertEqual(result["p"], 0.5)

        high_values = np.asarray([1, 1, 1, 0], dtype=np.int8)
        low_values = np.asarray([0, 0, 1, 0], dtype=np.int8)
        rng = np.random.default_rng(174438191)
        sampled = rng.integers(0, 4, size=(20000, 4))
        expected = np.quantile((high_values - low_values)[sampled].mean(axis=1), [0.025, 0.975])
        np.testing.assert_allclose(result["ci95"], expected, rtol=0, atol=0)

        self.assertEqual(result["high"]["flips"], 3)
        self.assertEqual(result["high"]["r_only"], 2)
        self.assertEqual(result["high"]["c_only"], 1)
        self.assertEqual(result["high"]["both_correct"], 0)
        self.assertEqual(result["high"]["both_failed"], 1)
        self.assertAlmostEqual(result["high"]["mean_a"], 3.5)
        self.assertAlmostEqual(result["high"]["mean_kl"], 0.7)
        self.assertAlmostEqual(result["high"]["mean_local"], 0.625)
        self.assertAlmostEqual(result["high"]["mean_pos"], 25.0)
        self.assertAlmostEqual(result["high"]["mean_tokens"], 26.625)
        self.assertEqual(result["high"]["unclosed"], 1)
        self.assertEqual(result["high"]["post_close"], 1)

        self.assertEqual(result["low"]["flips"], 1)
        self.assertEqual(result["low"]["r_only"], 0)
        self.assertEqual(result["low"]["c_only"], 1)
        self.assertEqual(result["low"]["both_correct"], 1)
        self.assertEqual(result["low"]["both_failed"], 2)
        self.assertAlmostEqual(result["low"]["mean_a"], 2.5)
        self.assertAlmostEqual(result["low"]["mean_kl"], 0.5)
        self.assertAlmostEqual(result["low"]["mean_local"], 0.3125)
        self.assertAlmostEqual(result["low"]["mean_pos"], 125.0)
        self.assertAlmostEqual(result["low"]["mean_tokens"], 29.125)
        self.assertEqual(result["low"]["unclosed"], 1)
        self.assertEqual(result["low"]["post_close"], 1)
        json.dumps(result, allow_nan=False)

    def test_row_order_does_not_change_results(self):
        rows = make_rows()
        self.assertEqual(onptq_pair.summarize(rows), onptq_pair.summarize(list(reversed(rows))))

    def test_rejects_duplicate_missing_and_inconsistent_rows(self):
        rows = make_rows()
        with self.assertRaisesRegex(ValueError, "duplicate row"):
            onptq_pair.summarize(rows + [dict(rows[0])])
        with self.assertRaisesRegex(ValueError, "missing rows"):
            onptq_pair.summarize(rows[1:])

        inconsistent = [dict(row) for row in rows]
        inconsistent[1]["e"] += 0.01
        with self.assertRaisesRegex(ValueError, "inconsistent e"):
            onptq_pair.summarize(inconsistent)

        illegal = [dict(row) for row in rows]
        for row in illegal:
            if row["problem_id"] == "p1" and row["band"] == "low":
                row["a"] = 9.0
        with self.assertRaisesRegex(ValueError, "illegal high/low pair"):
            onptq_pair.summarize(illegal)


if __name__ == "__main__":
    unittest.main()
