"""CPU tests for the same-prefix paired close probe.

Run from the repository root with:
    python3 -m unittest discover -s tests -v
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval import run_paired_close_probe as probe


FULL = ROOT / probe.DEFAULT_INPUT_DIR
SCRIPT = ROOT / "scripts/eval/run_paired_close_probe.py"


def run_prepare(output_dir, *extra):
    with tempfile.TemporaryDirectory(dir="/private/tmp") as blocker_dir:
        blocker = Path(blocker_dir)
        for module in ("vllm", "torch", "transformers"):
            (blocker / f"{module}.py").write_text(
                f"raise AssertionError('{module} imported during CPU preparation')\n",
                encoding="utf-8",
            )
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([str(blocker), str(ROOT)])
        env["PYTHONPYCACHEPREFIX"] = str(blocker / "pycache")
        return subprocess.run(
            [
                sys.executable, str(SCRIPT), "--input-dir", str(FULL),
                "--output-dir", str(output_dir), "--prepare-only", *extra,
            ],
            cwd=ROOT, env=env, text=True, capture_output=True, check=False,
        )


def synthetic_prediction(thinking, closed=True):
    token_ids = [151667, *thinking]
    completion = "<think>\n" + "continuous reasoning "
    if closed:
        token_ids.extend([151645, 42])
        completion += "</think>\n\\boxed{7}"
    else:
        completion += "still reasoning"
    return {
        "problem_id": "synthetic/problem.json",
        "group": "bf16",
        "run_id": "synthetic-run",
        "token_ids": token_ids,
        "generated_tokens": len(token_ids),
        "thinking_tokens": len(thinking),
        "completion": completion,
        "think_closed": closed,
        "correct_complete": closed,
        "unclosed_truncation": not closed,
    }


class FakeTokenizer:
    def get_vocab(self):
        return {probe.baseline.THINK_START: 151667, probe.baseline.THINK_END: 151645}

    def encode(self, text, add_special_tokens=False):
        if text == probe.FORCE_CLOSE_TEXT:
            return [198, 151645, 198]
        if text == "\n":
            return [198]
        raise AssertionError(f"Unexpected text to encode: {text!r}")

    def decode(self, token_ids, **kwargs):
        return "".join("\n" if token_id == 198 else f"<{token_id}>" for token_id in token_ids)


class FakeEngine:
    def __init__(self):
        self.calls = []

    def generate(self, prompts, sampling_params):
        self.calls.append((prompts, sampling_params))
        return [
            SimpleNamespace(
                prompt_token_ids=prompt["prompt_token_ids"], finished=True,
                outputs=[SimpleNamespace(token_ids=[7], text="\\boxed{7}",
                                         finish_reason="stop", stop_reason=None)],
            )
            for prompt in prompts
        ]


def result_row(prefix_id, source, target, intervention, state, closed, correct,
               tokens, post_reasoning=False):
    return {
        "prefix_id": prefix_id,
        "problem_id": f"problem/{prefix_id}",
        "pair_group": "normal_long" if prefix_id == "other-source" else "unclosed_or_lengthened",
        "prefix_source_model": source,
        "target_model": target,
        "intervention": intervention,
        "state_label": state,
        "think_closed": closed,
        "correct_complete": correct,
        "generated_tokens": tokens,
        "post_close_reasoning": post_reasoning,
        "unclosed_truncation": not closed,
    }


class PrepareOnlyTest(unittest.TestCase):
    def test_full_artifacts_prepare_only_real_run_and_continuity(self):
        input_paths = [FULL / "prompts.jsonl", FULL / "predictions_bf16.jsonl",
                       FULL / "predictions_w3a16_gptq_cot.jsonl"]
        before = {path: probe.file_sha256(path) for path in input_paths}
        with tempfile.TemporaryDirectory(dir="/private/tmp") as temporary:
            out = Path(temporary) / "out"
            completed = run_prepare(out)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            summary = json.loads(completed.stdout)
            self.assertEqual(summary["num_prompts"], 64)
            self.assertEqual(summary["num_selected_problems"], 64)
            self.assertEqual(summary["num_prefixes"], 512)
            self.assertEqual(summary["prefixes_by_source_model"], {
                "bf16": 256, "w3a16_gptq_cot": 256,
            })
            self.assertEqual(summary["prefixes_by_progress"], {
                "0.25": 128, "0.50": 128, "0.75": 128, "0.90": 128,
            })
            self.assertEqual(summary["selected_problems_by_pair_group"], {
                "normal_long": 16, "other": 31, "unclosed_or_lengthened": 17,
            })
            self.assertEqual(summary["prefixes_by_pair_group"], {
                "normal_long": 128, "other": 248, "unclosed_or_lengthened": 136,
            })
            self.assertEqual(summary["planned_generations"], 3072)
            self.assertEqual(summary["skipped_trajectories"], [])
            self.assertTrue(all(summary["continuity_checks"].values()))
            self.assertFalse((out / "summary.json").exists())
            self.assertFalse((out / "paired_probe_results.jsonl").exists())

            manifest = probe.baseline.read_rows(out / "prefix_manifest.jsonl")
            self.assertEqual(len(manifest), 512)
            problems, predictions, _, _, _ = probe.load_inputs(
                FULL, list(probe.DEFAULT_SOURCE_MODELS), list(probe.DEFAULT_TARGET_MODELS)
            )
            self.assertTrue(probe.validate_manifest(manifest, problems, predictions))
            source_rows = {
                model: {row["problem_id"]: row for row in rows}
                for model, rows in predictions.items()
            }
            for row in manifest:
                thinking, start, _ = probe.extract_thinking_token_ids(
                    source_rows[row["prefix_source_model"]][row["problem_id"]]
                )
                self.assertEqual(row["source_slice_start"], start)
                self.assertEqual(row["source_slice_end"], start + row["prefix_token_count"])
                self.assertEqual(row["prefix_token_ids"], thinking[:row["prefix_token_count"]])
                self.assertNotIn(151645, row["prefix_token_ids"])
                self.assertNotIn(151667, row["prefix_token_ids"])

            config = probe.baseline.read_json(out / "run_config.json")
            self.assertEqual(config["spec"]["seed"], 174438191)
            self.assertEqual(config["spec"]["temperature"], 0.6)
            self.assertEqual(config["spec"]["top_p"], 0.95)
            self.assertEqual(config["spec"]["top_k"], 20)
            self.assertEqual(config["spec"]["force_close_max_tokens"], 512)
            self.assertEqual(config["spec"]["max_tokens"], 16384)

            tampered = [dict(manifest[0])]
            tampered[0]["prefix_token_ids"] = [*tampered[0]["prefix_token_ids"][1:],
                                               tampered[0]["prefix_token_ids"][0]]
            with self.assertRaisesRegex(ValueError, "contiguous source thinking slice"):
                probe.validate_manifest(tampered, problems, predictions)
        self.assertEqual(before, {path: probe.file_sha256(path) for path in input_paths})

    def test_smoke_selects_representative_pair_groups(self):
        with tempfile.TemporaryDirectory(dir="/private/tmp") as temporary:
            out = Path(temporary) / "out"
            completed = run_prepare(out, "--smoke")
            self.assertEqual(completed.returncode, 0, completed.stderr)
            summary = json.loads(completed.stdout)
            self.assertEqual(summary["num_selected_problems"], 2)
            self.assertEqual(summary["num_prefixes"], 16)
            self.assertEqual(summary["selected_problems_by_pair_group"], {
                "normal_long": 1, "unclosed_or_lengthened": 1,
            })
            self.assertEqual(summary["planned_generations"], 96)
            config = probe.baseline.read_json(out / "run_config.json")
            self.assertEqual(config["spec"]["max_tokens"], 2048)

    def test_optional_w4_models_prepare_smoke(self):
        models = ["bf16", "w3a16_gptq_cot", "w4a16_gptq", "w4a16_awq"]
        with tempfile.TemporaryDirectory(dir="/private/tmp") as temporary:
            out = Path(temporary) / "out"
            completed = run_prepare(
                out, "--smoke", "--source-models", *models, "--target-models", *models,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            summary = json.loads(completed.stdout)
            self.assertEqual(summary["num_prefixes"], 32)
            self.assertEqual(summary["prefixes_by_source_model"], {
                "bf16": 8, "w3a16_gptq_cot": 8, "w4a16_gptq": 8, "w4a16_awq": 8,
            })
            self.assertEqual(summary["planned_generations"], 384)
            config = probe.baseline.read_json(out / "run_config.json")
            self.assertEqual(set(config["spec"]["checkpoints"]), set(models))
            self.assertTrue(all(config["spec"]["checkpoints"].values()))

    def test_existing_output_refuses_changed_manifest(self):
        with tempfile.TemporaryDirectory(dir="/private/tmp") as temporary:
            out = Path(temporary) / "out"
            first = run_prepare(out, "--smoke")
            self.assertEqual(first.returncode, 0, first.stderr)
            manifest_before = (out / "prefix_manifest.jsonl").read_bytes()
            second = run_prepare(out, "--smoke", "--progress", "0.5")
            self.assertNotEqual(second.returncode, 0)
            self.assertIn("Run settings differ", second.stderr)
            self.assertEqual(manifest_before, (out / "prefix_manifest.jsonl").read_bytes())


class PrefixSliceTest(unittest.TestCase):
    def test_contiguous_prefix_lengths_and_bounds(self):
        thinking = list(range(100, 200))
        row = synthetic_prediction(thinking)
        extracted, start, stop = probe.extract_thinking_token_ids(row)
        self.assertEqual(extracted, thinking)
        self.assertEqual((start, stop), (1, 101))
        for progress, expected in zip(probe.DEFAULT_PROGRESS, (25, 50, 75, 90)):
            length = probe.prefix_token_count(len(thinking), progress)
            self.assertEqual(length, expected)
            self.assertEqual(extracted[:length], thinking[:length])
            self.assertLessEqual(length, len(thinking))
        for progress in (0, 1, -0.1, 1.1):
            with self.assertRaises(ValueError):
                probe.prefix_token_count(len(thinking), progress)
        with self.assertRaises(ValueError):
            probe.prefix_token_count(0, 0.5)

    def test_unclosed_trajectory_uses_all_remaining_thinking_tokens(self):
        thinking = list(range(100, 140))
        row = synthetic_prediction(thinking, closed=False)
        extracted, start, stop = probe.extract_thinking_token_ids(row)
        self.assertEqual(extracted, thinking)
        self.assertEqual((start, stop), (1, len(row["token_ids"])))
        row["thinking_tokens"] += 1
        with self.assertRaises(ValueError):
            probe.extract_thinking_token_ids(row)


class InterventionTest(unittest.TestCase):
    def setUp(self):
        self.row = {
            "prefix_id": "p::bf16::0.50",
            "problem_id": "p",
            "answer": "7",
            "pair_group": "other",
            "prefix_source_model": "bf16",
            "source_run_id": "run",
            "progress": 0.5,
            "prefix_token_count": 3,
            "prefix_token_ids_sha256": "hash",
            "prompt_token_ids": [11, 12],
            "think_open_token_ids": [151667],
            "prefix_token_ids": [101, 102, 103],
        }
        self.spec = {
            "max_model_len": 18432, "max_tokens": 1000, "force_close_max_tokens": 512,
        }
        self.base = [11, 12, 151667, 101, 102, 103]

    def test_three_interventions_share_prefix_and_neutral_token_count(self):
        requests = {
            mode: probe.build_intervention_requests(
                [self.row], mode, FakeTokenizer(), self.spec
            )[0]
            for mode in probe.INTERVENTIONS
        }
        self.assertEqual(requests["natural"]["input_token_ids"], self.base)
        self.assertEqual(requests["natural"]["injection_token_ids"], [])
        self.assertEqual(requests["natural"]["max_tokens"], 1000)
        self.assertEqual(requests["force_close"]["input_token_ids"],
                         [*self.base, 198, 151645, 198])
        self.assertEqual(requests["force_close"]["injection_text"], "\n</think>\n")
        self.assertEqual(requests["force_close"]["max_tokens"], 512)
        self.assertEqual(requests["neutral_boundary"]["injection_token_ids"], [198, 198, 198])
        self.assertEqual(requests["neutral_boundary"]["injection_text"], "\n\n\n")
        self.assertEqual(requests["neutral_boundary"]["max_tokens"], 1000)
        self.assertEqual(len(requests["neutral_boundary"]["injection_token_ids"]),
                         len(requests["force_close"]["injection_token_ids"]))
        self.assertEqual(len(requests["neutral_boundary"]["input_token_ids"]),
                         len(requests["force_close"]["input_token_ids"]))

    def test_context_cap_and_force_close_budget(self):
        self.spec["max_model_len"] = len(self.base) + 10
        natural = probe.build_intervention_requests(
            [self.row], "natural", FakeTokenizer(), self.spec
        )[0]
        neutral = probe.build_intervention_requests(
            [self.row], "neutral_boundary", FakeTokenizer(), self.spec
        )[0]
        self.assertEqual(natural["max_tokens"], 7)
        self.assertEqual(neutral["max_tokens"], 7)
        self.assertTrue(natural["context_limited"])
        with self.assertRaisesRegex(ValueError, "fewer than 512"):
            probe.build_intervention_requests(
                [self.row], "force_close", FakeTokenizer(), self.spec
            )

    def test_generate_requests_pairs_sampling_params_per_prompt(self):
        requests = [
            {"prefix_id": "p1", "input_token_ids": [1, 2], "max_tokens": 10},
            {"prefix_id": "p2", "input_token_ids": [3, 4], "max_tokens": 20},
        ]
        engine = FakeEngine()
        with mock.patch.object(
            probe, "make_sampling_params",
            side_effect=lambda stop_ids, max_tokens, seed: {
                "stop_ids": stop_ids, "max_tokens": max_tokens, "seed": seed,
            },
        ):
            generated, elapsed = probe.generate_requests(
                engine, requests, [151645],
                {"max_num_seqs": 2, "seed": 174438191},
            )
        self.assertEqual(len(generated), 2)
        self.assertGreaterEqual(elapsed, 0)
        prompts, params = engine.calls[0]
        self.assertEqual(prompts, [
            {"prompt_token_ids": [1, 2]}, {"prompt_token_ids": [3, 4]},
        ])
        self.assertEqual([param["max_tokens"] for param in params], [10, 20])
        self.assertTrue(all(param["seed"] == 174438191 for param in params))


class DiagnosisAndCalibrationTest(unittest.TestCase):
    def request(self, intervention):
        return {
            "intervention": intervention, "answer": "7", "prefix_id": "p",
            "problem_id": "p", "pair_group": "other", "prefix_source_model": "bf16",
            "source_run_id": "run", "progress": 0.5, "prefix_token_count": 10,
            "prefix_token_ids_sha256": "hash", "input_token_count": 20,
            "injection_token_ids": [], "injection_text": "",
            "requested_max_tokens": 1000, "max_tokens": 1000, "context_limited": False,
        }

    def output(self, text, finish="stop"):
        return SimpleNamespace(
            token_ids=[7], text=text, finish_reason=finish, stop_reason=None,
        )

    def test_answer_extraction_and_post_close_reasoning(self):
        natural = probe.diagnose_generation(
            self.request("natural"),
            self.output("We need to check. </think>\nThus \\boxed{7}"),
            "bf16", "model", None,
        )
        self.assertTrue(natural["think_closed"])
        self.assertTrue(natural["correct_complete"])
        self.assertEqual(natural["boxed_answer"], "7")
        self.assertTrue(natural["post_close_reasoning"])
        forced = probe.diagnose_generation(
            self.request("force_close"), self.output("\\boxed{7}"), "bf16", "model", None,
        )
        self.assertTrue(forced["think_closed"])
        self.assertTrue(forced["correct_complete"])
        self.assertFalse(forced["post_close_reasoning"])
        unclosed = probe.diagnose_generation(
            self.request("natural"), self.output("\\boxed{7}", finish="length"),
            "bf16", "model", None,
        )
        self.assertFalse(unclosed["think_closed"])
        self.assertFalse(unclosed["correct_complete"])
        self.assertTrue(unclosed["unclosed_truncation"])
        self.assertEqual(
            probe.baseline.last_boxed("first \\boxed{1}, then \\boxed{\\frac{7}{2}}"),
            "\\frac{7}{2}",
        )

    def test_calibration_ready_need_and_unresolved(self):
        rows = []
        for prefix_id, forced_correct, natural_correct in (
            ("ready", True, True), ("need", False, True), ("unresolved", False, False),
        ):
            for intervention, correct in (("force_close", forced_correct), ("natural", natural_correct)):
                rows.append({
                    "prefix_id": prefix_id, "target_model": "bf16",
                    "intervention": intervention, "correct_complete": correct,
                    "post_close_reasoning": False, "think_closed": True,
                })
        calibration = probe.calibrate_prefix_states(rows)
        self.assertEqual(calibration["ready"]["state_label"], probe.READY_TO_CLOSE)
        self.assertEqual(calibration["need"]["state_label"], probe.NEED_MORE_THINKING)
        self.assertEqual(calibration["unresolved"]["state_label"], probe.UNRESOLVED)
        target_row = dict(rows[0], target_model="w3a16_gptq_cot")
        probe.attach_state_labels([target_row], calibration)
        self.assertEqual(target_row["state_label"], probe.READY_TO_CLOSE)
        self.assertEqual(target_row["calibration_evidence"]["replicate_count"], 1)
        with self.assertRaisesRegex(ValueError, "lacks BF16"):
            probe.calibrate_prefix_states([rows[0]])


class SummaryTest(unittest.TestCase):
    def test_stratified_rates_and_target_minus_bf16_paired_deltas(self):
        rows = []
        for prefix_id, state in (("ready", probe.READY_TO_CLOSE), ("need", probe.NEED_MORE_THINKING)):
            for target in ("bf16", "w3a16_gptq_cot"):
                for intervention in probe.INTERVENTIONS:
                    if state == probe.READY_TO_CLOSE:
                        closed = not (target == "w3a16_gptq_cot" and intervention == "natural")
                        correct = closed and (target == "bf16" or intervention != "force_close")
                        tokens = 10 if target == "bf16" else 20
                        post = target == "w3a16_gptq_cot" and intervention == "force_close"
                    else:
                        closed = True
                        correct = intervention != "force_close"
                        tokens = 30 if target == "bf16" else 40
                        post = False
                    rows.append(result_row(
                        prefix_id, "bf16", target, intervention, state,
                        closed, correct, tokens, post,
                    ))
        for target, closed, correct, tokens in (
            ("bf16", True, True, 15), ("w3a16_gptq_cot", False, False, 25),
        ):
            rows.append(result_row(
                "other-source", "w3a16_gptq_cot", target, "natural",
                probe.READY_TO_CLOSE, closed, correct, tokens,
            ))
        summary = probe.summarize_results(rows, ["bf16", "w3a16_gptq_cot"])
        self.assertEqual(summary["totals"]["num_prefixes"], 3)
        self.assertEqual(summary["by_pair_group"]["normal_long"]["totals"]["num_prefixes"], 1)
        unclosed_group = summary["by_pair_group"]["unclosed_or_lengthened"]
        self.assertEqual(unclosed_group["totals"]["num_prefixes"], 2)
        self.assertTrue(all(row["prefix_source_model"] == "bf16" for row in unclosed_group["paired_deltas"]))
        self.assertEqual(summary["totals"]["calibration_counts"], {
            probe.NEED_MORE_THINKING: 1, probe.READY_TO_CLOSE: 2,
        })
        strata = {
            (row["prefix_source_model"], row["intervention"], row["state_label"], row["target_model"]): row
            for row in summary["strata"]
        }
        ready_natural = strata[("bf16", "natural", probe.READY_TO_CLOSE, "w3a16_gptq_cot")]
        self.assertEqual(ready_natural["natural_closure_rate"], 0)
        self.assertEqual(ready_natural["correct_complete_rate"], 0)
        self.assertEqual(ready_natural["mean_continuation_tokens"], 20)
        need_forced = strata[("bf16", "force_close", probe.NEED_MORE_THINKING, "w3a16_gptq_cot")]
        self.assertEqual(need_forced["premature_close_error_rate"], 1)
        self.assertIsNone(need_forced["natural_closure_rate"])
        self.assertIn(("w3a16_gptq_cot", "natural", probe.READY_TO_CLOSE, "bf16"), strata)
        deltas = {
            (row["prefix_source_model"], row["intervention"], row["state_label"]): row
            for row in summary["paired_deltas"]
        }
        ready_delta = deltas[("bf16", "natural", probe.READY_TO_CLOSE)]
        self.assertEqual(ready_delta["delta_natural_closure_rate"], -1)
        self.assertEqual(ready_delta["delta_correct_complete_rate"], -1)
        self.assertEqual(ready_delta["delta_mean_continuation_tokens"], 10)
        need_delta = deltas[("bf16", "force_close", probe.NEED_MORE_THINKING)]
        self.assertEqual(need_delta["delta_premature_close_error_rate"], 0)
        self.assertEqual(deltas[("w3a16_gptq_cot", "natural", probe.READY_TO_CLOSE)]
                         ["delta_natural_closure_rate"], -1)


if __name__ == "__main__":
    unittest.main()
