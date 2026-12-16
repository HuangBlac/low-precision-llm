import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/eval"))
import m1_w4_stats as m1_w4_stats


REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts/eval/m1_w4_stats.py"


def prediction(problem_id, length, delivered=False, unclosed=False, post_think=False):
    return {
        "problem_id": problem_id,
        "generated_tokens": length,
        "token_ids": list(range(100, 100 + length)),
        "correct_complete": delivered,
        "unclosed_truncation": unclosed,
        "post_think_truncation": post_think,
    }


def reference_row(problem_id, level, length, awq_mean, gptq_mean):
    return {
        "problem_id": problem_id,
        "level": level,
        "kl": [awq_mean] * length,
        "tokens": list(range(length)),
    }, {
        "problem_id": problem_id,
        "level": level,
        "kl": [gptq_mean] * length,
        "tokens": list(range(length)),
    }


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def make_dataset(root):
    awq_predictions = []
    gptq_predictions = []
    for index in range(64):
        problem_id = f"behavior/{index:02d}"
        awq_predictions.append(prediction(
            problem_id,
            10 + index % 3,
            delivered=index < 20,
            unclosed=index % 11 == 0,
            post_think=index % 13 == 0,
        ))
        gptq_predictions.append(prediction(
            problem_id,
            12 + index % 4,
            delivered=False,
            unclosed=index % 7 == 0,
            post_think=index % 17 == 0,
        ))
    write_jsonl(root / "predictions_w4a16_awq.jsonl", awq_predictions)
    write_jsonl(root / "predictions_w4a16_gptq.jsonl", gptq_predictions)
    awq_reference = []
    gptq_reference = []
    for index in range(16):
        level = 4 if index < 8 else 5
        awq, gptq = reference_row(
            f"reference/{index:02d}", level, 2 + index % 3,
            1.0 + 0.5 * (index % 3), 0.25,
        )
        awq_reference.append(awq)
        gptq_reference.append(gptq)
    write_jsonl(root / "kl_awq.jsonl", awq_reference)
    write_jsonl(root / "kl_gptq.jsonl", gptq_reference)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def mutate_jsonl(path, mutation):
    rows = read_jsonl(path)
    mutation(rows)
    write_jsonl(path, rows)


class TestW4Stats(unittest.TestCase):
    def test_weighted_kl_is_ratio_of_sums(self):
        rows = [
            {
                "token_count": 1,
                "awq_kl_sum": 10.0,
                "gptq_kl_sum": 0.0,
                "awq_mean_kl": 10.0,
                "gptq_mean_kl": 0.0,
                "delta_kl_sum": 10.0,
            },
            {
                "token_count": 9,
                "awq_kl_sum": 0.0,
                "gptq_kl_sum": 0.0,
                "awq_mean_kl": 0.0,
                "gptq_mean_kl": 0.0,
                "delta_kl_sum": 0.0,
            },
        ]
        result = m1_w4_stats.weighted_kl(rows)
        self.assertEqual(result["token_count"], 10)
        self.assertEqual(result["awq_token_weighted_kl"], 1.0)
        self.assertEqual(result["gptq_token_weighted_kl"], 0.0)
        self.assertEqual(result["delta_kl"], 1.0)

    def test_stratified_bootstrap_matches_explicit_paired_draws(self):
        rows = [
            {"level": 4, "token_count": 1, "delta_kl_sum": 2.0},
            {"level": 4, "token_count": 3, "delta_kl_sum": -1.0},
            {"level": 5, "token_count": 2, "delta_kl_sum": 4.0},
            {"level": 5, "token_count": 4, "delta_kl_sum": 3.0},
        ]
        replicates = 128
        seed = 20261214
        rng = np.random.default_rng(seed)
        expected = []
        for _ in range(replicates):
            total = 0.0
            tokens = 0
            for level in (4, 5):
                group = [row for row in rows if row["level"] == level]
                draws = rng.integers(0, len(group), size=len(group))
                for draw in draws:
                    total += group[draw]["delta_kl_sum"]
                    tokens += group[draw]["token_count"]
            expected.append(total / tokens)
        actual = m1_w4_stats.stratified_kl_bootstrap(rows, replicates, seed)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=0)

    def test_behavior_bootstrap_matches_explicit_paired_draws(self):
        rows = [
            {
                "awq_delivered": True, "gptq_delivered": False,
                "awq_length": 5, "gptq_length": 8,
                "awq_unclosed_truncation": False, "gptq_unclosed_truncation": True,
                "awq_post_think_truncation": True, "gptq_post_think_truncation": False,
            },
            {
                "awq_delivered": False, "gptq_delivered": True,
                "awq_length": 7, "gptq_length": 6,
                "awq_unclosed_truncation": True, "gptq_unclosed_truncation": False,
                "awq_post_think_truncation": False, "gptq_post_think_truncation": True,
            },
            {
                "awq_delivered": True, "gptq_delivered": True,
                "awq_length": 9, "gptq_length": 4,
                "awq_unclosed_truncation": False, "gptq_unclosed_truncation": False,
                "awq_post_think_truncation": False, "gptq_post_think_truncation": False,
            },
            {
                "awq_delivered": False, "gptq_delivered": False,
                "awq_length": 2, "gptq_length": 3,
                "awq_unclosed_truncation": False, "gptq_unclosed_truncation": True,
                "awq_post_think_truncation": True, "gptq_post_think_truncation": False,
            },
        ]
        replicates = 64
        seed = 20261215
        rng = np.random.default_rng(seed)
        deltas = np.asarray([
            [1, -3, -1, 1],
            [-1, 1, 1, -1],
            [0, 5, 0, 0],
            [0, -1, -1, 1],
        ], dtype=np.float64)
        expected = []
        for _ in range(replicates):
            draws = rng.integers(0, len(rows), size=len(rows))
            expected.append(deltas[draws].mean(axis=0))
        actual = m1_w4_stats.behavior_bootstrap(rows, replicates, seed)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=0)

    def test_exact_mcnemar_and_two_pair_holm_with_missing_pair(self):
        cases = [
            (0, 0, 1.0),
            (1, 0, 1.0),
            (2, 0, 0.5),
            (5, 0, 0.0625),
            (6, 0, 0.03125),
            (3, 2, 1.0),
            (8, 2, 0.109375),
        ]
        for awq_only, gptq_only, expected in cases:
            with self.subTest(awq_only=awq_only, gptq_only=gptq_only):
                result = m1_w4_stats.exact_mcnemar(awq_only, gptq_only)
                self.assertEqual(result["discordant_pairs"], awq_only + gptq_only)
                self.assertEqual(result["p_two_sided_exact"], expected)
        self.assertEqual(m1_w4_stats.holm_adjust([0.01, None]), [0.02, 1.0])
        self.assertEqual(m1_w4_stats.holm_adjust([0.03, None]), [0.06, 1.0])
        self.assertEqual(m1_w4_stats.holm_adjust([0.5, 0.01]), [0.5, 0.02])

    def test_kl_decision_and_pair_classification_rules(self):
        decided = m1_w4_stats._kl_decision(
            1.0, [0.5, 1.5], [{"delta_kl": 1.0}, {"delta_kl": 0.75}]
        )
        self.assertEqual(decided["status"], "decided")
        self.assertEqual(decided["direction"], "awq_greater_than_gptq")
        for point, interval, loo, reason in [
            (0.0, [-0.1, 0.1], [0.0], "point_estimate_zero"),
            (1.0, [-0.1, 1.5], [1.0], "bootstrap_ci_includes_zero"),
            (1.0, [0.5, 1.5], [0.0], "leave_one_out_zero"),
            (1.0, [0.5, 1.5], [-0.1], "leave_one_out_sign_change"),
        ]:
            with self.subTest(reason=reason):
                result = m1_w4_stats._kl_decision(
                    point, interval, [{"delta_kl": value} for value in loo]
                )
                self.assertEqual(result["status"], "undecided")
                self.assertIn(reason, result["undecided_reasons"])

        def behavior(delta, status="decided"):
            return {
                "delivery_rate": {"delta_awq_minus_gptq": delta},
                "direction_decision": {
                    "status": status,
                    "direction": "awq_greater_than_gptq" if delta > 0 else "awq_less_than_gptq",
                    "undecided_reasons": [] if status == "decided" else ["not_significant"],
                },
            }

        kl = {"delta_kl": 1.0, "status": "decided", "direction": "awq_greater_than_gptq",
              "undecided_reasons": []}
        self.assertEqual(m1_w4_stats._classify_pair(kl, behavior(0.2))["classification"],
                         "reverse")
        self.assertEqual(m1_w4_stats._classify_pair(kl, behavior(-0.2))["classification"],
                         "consistent")
        lower = dict(kl, delta_kl=-1.0, direction="awq_less_than_gptq")
        self.assertEqual(m1_w4_stats._classify_pair(lower, behavior(0.2))["classification"],
                         "consistent")
        self.assertEqual(m1_w4_stats._classify_pair(kl, behavior(0.0))["point_sign_relation"],
                         "tie")
        undecided = m1_w4_stats._classify_pair(kl, behavior(0.2, "undecided"))
        self.assertEqual(undecided["classification"], "undecided")
        self.assertFalse(undecided["decidable"])

    def test_cli_synthetic_end_to_end(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_dataset(root)
            out = root / "nested" / "stats.json"
            completed = subprocess.run(
                [sys.executable, str(SCRIPT), str(root), str(out)],
                cwd=REPO, text=True, capture_output=True, check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            result = json.loads(out.read_text(encoding="utf-8"))
            json.dumps(result, allow_nan=False)
            self.assertEqual(result["scope"]["comparison"], "W4 AWQ (A) versus W4 GPTQ (B)")
            self.assertEqual(result["scope"]["cross_recipe_summary"]["status"], "not_computed")
            self.assertEqual(result["kl"]["n_questions"], 16)
            self.assertEqual(result["kl"]["level_counts"], {"4": 8, "5": 8})
            self.assertEqual(len(result["kl"]["leave_one_out"]), 16)
            self.assertEqual(result["kl"]["bootstrap"]["replicates"], 20_000)
            self.assertEqual(result["kl"]["bootstrap"]["seed"], 20261214)
            self.assertGreater(result["kl"]["bootstrap_ci95"][0], 0)
            self.assertEqual(result["kl"]["status"], "decided")
            self.assertTrue(all(row["delta_kl"] > 0 for row in result["kl"]["leave_one_out"]))

            reference = result["reference_questions"]
            token_count = sum(row["token_count"] for row in reference)
            awq_sum = math.fsum(row["awq_kl_sum"] for row in reference)
            gptq_sum = math.fsum(row["gptq_kl_sum"] for row in reference)
            self.assertAlmostEqual(result["kl"]["awq_token_weighted_kl"], awq_sum / token_count)
            self.assertAlmostEqual(result["kl"]["gptq_token_weighted_kl"], gptq_sum / token_count)
            self.assertAlmostEqual(result["kl"]["delta_kl"], (awq_sum - gptq_sum) / token_count)
            self.assertAlmostEqual(
                result["kl"]["equal_question_weighted_delta_kl"],
                math.fsum(row["awq_mean_kl"] - row["gptq_mean_kl"] for row in reference) / 16,
            )

            behavior = result["behavior"]
            self.assertEqual(behavior["n_questions"], 64)
            self.assertEqual(behavior["bootstrap"]["replicates"], 20_000)
            self.assertEqual(behavior["bootstrap"]["seed"], 20261215)
            self.assertEqual(behavior["delivery_rate"]["awq_count"], 20)
            self.assertEqual(behavior["delivery_rate"]["gptq_count"], 0)
            self.assertAlmostEqual(behavior["delivery_rate"]["delta_awq_minus_gptq"], 20 / 64)
            self.assertEqual(behavior["mcnemar"]["awq_only"], 20)
            self.assertEqual(behavior["mcnemar"]["gptq_only"], 0)
            expected_p = 2 / (2 ** 20)
            self.assertEqual(behavior["mcnemar"]["p_two_sided_exact"], expected_p)
            self.assertEqual(behavior["mcnemar"]["holm"]["family_size"], 2)
            self.assertIsNone(behavior["mcnemar"]["holm"]["family_p_values"]["math_vs_wikitext"])
            self.assertEqual(behavior["mcnemar"]["holm"]["missing_pair_imputed_p"], 1.0)
            self.assertAlmostEqual(behavior["mcnemar"]["holm"]["adjusted_p"], 2 * expected_p)
            self.assertTrue(behavior["mcnemar"]["holm"]["reject_at_family_alpha"])
            self.assertEqual(behavior["direction_decision"]["status"], "decided")
            self.assertEqual(result["comparison"]["classification"], "reverse")
            self.assertTrue(result["comparison"]["decidable"])
            self.assertEqual(len(result["behavior_questions"]), 64)

    def test_reproducible_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_dataset(root)
            first = m1_w4_stats.compute_statistics(root, replicates=128)
            second = m1_w4_stats.compute_statistics(root, replicates=128)
            self.assertEqual(first, second)

    def test_input_validation_rejects_mismatches(self):
        cases = [
            (
                "predictions_w4a16_awq.jsonl",
                lambda rows: rows[1].update(problem_id=rows[0]["problem_id"]),
                "duplicate problem_id",
            ),
            (
                "predictions_w4a16_gptq.jsonl",
                lambda rows: rows[0].update(problem_id="different"),
                "problem_id sets differ",
            ),
            (
                "predictions_w4a16_awq.jsonl",
                lambda rows: rows[0].update(generated_tokens=rows[0]["generated_tokens"] + 1),
                "does not match token_ids length",
            ),
            (
                "predictions_w4a16_awq.jsonl",
                lambda rows: rows[0].update(correct_complete=1),
                "must be a boolean",
            ),
            (
                "kl_awq.jsonl",
                lambda rows: rows[0].update(level=6),
                "level must be 4 or 5",
            ),
            (
                "kl_awq.jsonl",
                lambda rows: rows[0]["kl"].pop(),
                "kl and tokens lengths differ",
            ),
            (
                "kl_awq.jsonl",
                lambda rows: rows[0]["kl"].__setitem__(0, float("nan")),
                "finite number",
            ),
            (
                "kl_gptq.jsonl",
                lambda rows: rows[0]["tokens"].__setitem__(0, 999),
                "token mismatch",
            ),
            (
                "kl_gptq.jsonl",
                lambda rows: rows[0].update(problem_id="different"),
                "KL problem_id sets differ",
            ),
            (
                "kl_gptq.jsonl",
                lambda rows: rows[0].update(level=5 if rows[0]["level"] == 4 else 4),
                "level mismatch",
            ),
            (
                "kl_awq.jsonl",
                lambda rows: rows.pop(),
                "expected 16 rows",
            ),
        ]
        for filename, mutation, message in cases:
            with self.subTest(filename=filename, message=message), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                make_dataset(root)
                mutate_jsonl(root / filename, mutation)
                with self.assertRaisesRegex(ValueError, message):
                    m1_w4_stats.load_inputs(root)

    def test_input_validation_requires_both_reference_levels(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_dataset(root)
            for filename in ("kl_awq.jsonl", "kl_gptq.jsonl"):
                mutate_jsonl(root / filename, lambda rows: [row.update(level=5) for row in rows])
            with self.assertRaisesRegex(ValueError, "both levels 4 and 5"):
                m1_w4_stats.load_inputs(root)


if __name__ == "__main__":
    unittest.main()
