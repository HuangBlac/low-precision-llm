"""CPU checks for Phase 2B splitting, gradients, patching, and statistics."""

import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from types import SimpleNamespace

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval import run_v3_phase2b_minloop as minloop


class TinyProjectionModel(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.embedding = nn.Embedding(8, 3, dtype=torch.float64)
        with torch.no_grad():
            self.embedding.weight.copy_(
                torch.arange(24, dtype=torch.float64).reshape(8, 3) / 24
            )
        self.q_proj = nn.Linear(3, 8, bias=False, dtype=torch.float64)
        with torch.no_grad():
            self.q_proj.weight.copy_(weight)

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, input_ids, use_cache=False):
        return SimpleNamespace(logits=self.q_proj(self.embedding(input_ids)))


class SplitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.by_id, cls.scores, cls.grades, cls.hashes = minloop.load_phase2a(
            minloop.DEFAULT_PHASE2A
        )

    def test_frozen_40_23_cross_stratified_split(self):
        attribution, validation, audit = minloop.split_question_ids(
            self.by_id, self.grades, self.scores
        )
        self.assertEqual(len(attribution), 128)
        self.assertEqual(len(validation), 128)
        self.assertFalse(set(attribution) & set(validation))
        self.assertEqual(set(attribution) | set(validation), set(self.by_id))
        self.assertEqual(
            sum(audit["counts"][f"error_1_flip_{flip}"] for flip in (0, 1)), 40
        )
        self.assertEqual(
            sum(audit["counts"][f"error_{error}_flip_1"] for error in (0, 1)), 23
        )
        for label, counts in audit["strata"].items():
            self.assertEqual(
                counts["attribution"] + counts["validation"], counts["total"]
            )
            self.assertLessEqual(abs(counts["attribution"] - counts["validation"]), 1)

    def test_split_is_deterministic_but_seed_sensitive(self):
        first = minloop.split_question_ids(self.by_id, self.grades, self.scores)
        second = minloop.split_question_ids(self.by_id, self.grades, self.scores)
        other = minloop.split_question_ids(self.by_id, self.grades, self.scores, seed=7)
        self.assertEqual(first[:2], second[:2])
        self.assertNotEqual(first[0], other[0])


class GradientAndPatchTest(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(11)
        self.weight = torch.randn(8, 3, dtype=torch.float64, generator=generator)
        self.delta = torch.randn(8, 3, dtype=torch.float64, generator=generator) * 0.2
        self.model = TinyProjectionModel(self.weight)
        self.source = TinyProjectionModel(self.weight + self.delta)
        self.input_ids = [1, 2]
        self.correct = [3, 4]
        self.wrong = [3, 5]

    def objective(self):
        values = minloop.candidate_logps(
            self.model, self.input_ids, [self.correct, self.wrong]
        )
        return values[0]["mean_logp"] - values[1]["mean_logp"], -values[0]["mean_logp"]

    def test_only_candidate_tokens_enter_mean_logp(self):
        full = self.input_ids + self.correct
        logits = self.model(torch.tensor([full[:-1]])).logits[0]
        expected = (
            logits[len(self.input_ids) - 1 :]
            .log_softmax(dim=-1)
            .gather(1, torch.tensor(self.correct)[:, None])
            .mean()
            .item()
        )
        values = minloop.candidate_logps(
            self.model, self.input_ids, [self.correct, self.wrong]
        )
        self.assertAlmostEqual(values[0]["mean_logp"], expected, places=12)
        self.assertEqual(values[0]["positions"], len(self.correct))

    def test_signed_and_ce_sensitivity_match_finite_difference(self):
        result = minloop.compute_sensitivities(
            self.model,
            self.source,
            self.input_ids,
            self.correct,
            self.wrong,
            projection_count=1,
        )
        epsilon = 1e-5
        objectives = []
        for sign in (1, -1):
            with torch.no_grad():
                self.model.q_proj.weight.copy_(
                    self.weight + sign * epsilon * self.delta
                )
            objectives.append(self.objective())
        for index, field in enumerate(("signed", "ce_sensitivity")):
            finite_difference = (objectives[0][index] - objectives[1][index]) / (
                2 * epsilon
            )
            self.assertAlmostEqual(result[field]["q_proj"], finite_difference, places=7)

    def test_weight_swap_and_exception_restore(self):
        before = self.model.q_proj.weight.detach().clone()
        with minloop.weight_swap(
            self.model, self.source, ["q_proj"], projection_count=1
        ):
            self.assertTrue(
                torch.equal(self.model.q_proj.weight, self.source.q_proj.weight)
            )
            with self.assertRaisesRegex(RuntimeError, "injected"):
                with minloop.weight_swap(
                    self.model, self.source, ["q_proj"], projection_count=1
                ):
                    raise RuntimeError("injected")
            self.assertTrue(
                torch.equal(self.model.q_proj.weight, self.source.q_proj.weight)
            )
        self.assertTrue(torch.equal(self.model.q_proj.weight, before))

    def test_selection_uses_pivot_means_and_three_fixed_randoms(self):
        records = []
        for shift in (0.0, 0.1):
            names = [f"model.layers.{layer}.q_proj" for layer in range(26)]
            records.append(
                {
                    "positions": {
                        "pivot": {
                            "signed": {
                                name: shift + index for index, name in enumerate(names)
                            },
                            "ce_sensitivity": {
                                name: -index - shift for index, name in enumerate(names)
                            },
                            "reconstruction": {
                                name: {"mean_norm_squared": index - shift}
                                for index, name in enumerate(names)
                            },
                        }
                    }
                }
            )
        selection = minloop.build_selection(records)
        self.assertEqual(
            selection["selections"]["signed"], selection["rankings"]["signed"][:25]
        )
        self.assertEqual(
            selection["selections"]["ce"], selection["rankings"]["ce_sensitivity"][:25]
        )
        self.assertEqual(
            selection["selections"]["reconstruction"],
            selection["rankings"]["reconstruction"][:25],
        )
        for seed in minloop.RANDOM_SEEDS:
            group = selection["selections"][f"random_{seed}"]
            self.assertEqual(len(group), 25)
            self.assertEqual(len(set(group)), 25)
            self.assertEqual(
                group,
                sorted(
                    random.Random(seed).sample(
                        sorted(selection["rankings"]["signed"]), 25
                    )
                ),
            )


class CheckpointAndStatisticsTest(unittest.TestCase):
    def test_append_checkpoint_resume_and_atomic_json(self):
        with tempfile.TemporaryDirectory(dir="/private/tmp") as directory:
            path = Path(directory) / "records.jsonl"
            minloop.append_jsonl(path, {"problem_id": "a", "value": 1})
            minloop.append_jsonl(path, {"problem_id": "b", "value": 2})
            self.assertEqual(
                [row["problem_id"] for row in minloop.read_jsonl(path)], ["a", "b"]
            )
            done = {row["problem_id"] for row in minloop.read_jsonl(path)}
            for problem_id in ("a", "b", "c"):
                if problem_id not in done:
                    minloop.append_jsonl(path, {"problem_id": problem_id, "value": 3})
            self.assertEqual(len(minloop.read_jsonl(path)), 3)
            target = Path(directory) / "summary.json"
            minloop.write_json(target, {"ci95": [0, 1]})
            self.assertEqual(minloop.read_json(target), {"ci95": [0, 1]})
            self.assertFalse(target.with_suffix(".json.tmp").exists())

    def test_paired_bootstrap_sign_and_determinism(self):
        values = [1.0, 2.0, 3.0, 4.0]
        first = minloop.paired_stats(values)
        second = minloop.paired_stats(values)
        self.assertEqual(first, second)
        self.assertAlmostEqual(first["mean"], 2.5)
        self.assertGreater(first["ci95"][0], 0)
        negative = minloop.paired_stats([-value for value in values])
        self.assertLess(negative["ci95"][1], 0)

    def test_static_and_free_summary_end_to_end(self):
        _, by_id, scores, baseline_grades, _ = minloop.load_phase2a(
            minloop.DEFAULT_PHASE2A
        )
        attribution, validation, _ = minloop.split_question_ids(
            by_id, baseline_grades, scores
        )
        with tempfile.TemporaryDirectory(dir="/private/tmp") as directory:
            output = Path(directory)
            minloop.write_json(
                output / "run_config.json",
                {
                    "phase2a_dir": str(minloop.DEFAULT_PHASE2A),
                    "protocol": "synthetic",
                    "max_tokens": 256,
                },
            )
            minloop.write_json(
                output / "split.json",
                {"attribution": attribution, "validation": validation},
            )
            minloop.write_json(
                output / "selection.json", {"k": 25, "total_projections": 252}
            )
            minloop.write_json(
                output / "weight-share.json", {"projection_fraction": 25 / 252}
            )
            minloop.write_json(output / "parameter-counts.json", {})
            for problem_id in validation:
                for position in minloop.POSITIONS:
                    for direction, host in (
                        ("bf16_to_w3", "eager-bf16"),
                        ("w3_to_bf16", "eager-w3"),
                    ):
                        margin = (
                            scores[problem_id, position, "correct", host]
                            - scores[problem_id, position, "wrong", host]
                        )
                        for group in ("baseline", *minloop.GROUPS):
                            delta = (
                                0
                                if group == "baseline"
                                else (0.4 if group == "signed" else 0.1)
                            )
                            if direction == "bf16_to_w3":
                                delta = -delta
                            minloop.append_jsonl(
                                output / "static.jsonl",
                                dict(
                                    problem_id=problem_id,
                                    position_type=position,
                                    direction=direction,
                                    group=group,
                                    margin=margin + delta,
                                ),
                            )
            static = minloop.static_summary(output)
            self.assertTrue(static["decision"]["forward_vs_random_pass"])
            self.assertTrue(static["decision"]["reverse_displacement_negative"])
            self.assertAlmostEqual(static["decision"]["reverse_vs_random"], -0.3)
            for problem_id in validation:
                for seed in minloop.SEEDS:
                    for arm in minloop.ARMS:
                        minloop.append_jsonl(
                            output / "free.jsonl",
                            {"problem_id": problem_id, "seed": seed, "arm": arm},
                        )
                        minloop.append_jsonl(
                            output / "grades.jsonl",
                            {
                                "problem_id": problem_id,
                                "seed": seed,
                                "arm": arm,
                                "status": "C" if arm == "signed" else "E",
                            },
                        )
            free = minloop.free_summary(output, output / "grades.jsonl")
            self.assertEqual(free["grading"], "complete")
            self.assertLess(
                free["metrics"]["signed_minus_random"]["all_trials"]["ci95"][1], 0
            )


if __name__ == "__main__":
    unittest.main()
