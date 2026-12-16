"""CPU-only tests for frozen controlled-correction continuations.

Run from the repository root with:
    python3 -m unittest tests.test_controlled_correction -v
"""

import contextlib
import io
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

from scripts.eval import run_controlled_correction as controlled


SCRIPT = ROOT / "scripts/eval/run_controlled_correction.py"


class FakeTokenizer:
    def get_vocab(self):
        return {controlled.THINK_START: 151667, controlled.THINK_END: 151645}

    def encode(self, text, add_special_tokens=False):
        if add_special_tokens:
            raise AssertionError("Prefix encoding must disable special tokens")
        return [10000 + ord(character) for character in text]


class FakeSamplingParams:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class FakeEngine:
    def __init__(self, fail_on_call=None):
        self.calls = []
        self.fail_on_call = fail_on_call

    def generate(self, prompts, sampling_params, use_tqdm=False):
        self.calls.append((prompts, sampling_params, use_tqdm))
        if len(self.calls) == self.fail_on_call:
            raise RuntimeError("synthetic interruption")
        return [
            SimpleNamespace(
                prompt_token_ids=prompt["prompt_token_ids"],
                outputs=[
                    SimpleNamespace(
                        token_ids=[151645, 42],
                        text="</think>\n\\boxed{7}",
                        finish_reason="stop",
                    )
                ],
            )
            for prompt in prompts
        ]


def write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )


def make_fixture(directory, problem_count=2):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    prompts = []
    predictions = []
    manifest = []
    for index in range(problem_count):
        problem_id = f"test/synthetic/{index}.json"
        question = f"What is x in synthetic problem {index}?"
        prompts.append(
            {
                "problem_id": problem_id,
                "problem": question,
                "prompt_token_ids": [10, 20, 151667],
            }
        )
        predictions.append(
            {
                "problem_id": problem_id,
                "group": "bf16",
                "token_ids": [151667, 99, 100],
            }
        )
        manifest.append(
            {
                "problem_id": problem_id,
                "question": question,
                "correct_prefix": "I get x = 2.",
                "wrong_prefix": "I get x = 3.",
                "cue": "Wait, I should check the sign in my last step.",
                "rule": {"target": "x", "acceptable": ["2"]},
            }
        )
    write_jsonl(directory / "prompts.jsonl", prompts)
    write_jsonl(directory / "predictions_bf16.jsonl", predictions)
    write_jsonl(directory / "manifest.jsonl", manifest)
    return directory


def cli_args(fixture, output_dir, *extra):
    return [
        "--manifest", str(fixture / "manifest.jsonl"),
        "--prompts", str(fixture / "prompts.jsonl"),
        "--predictions", str(fixture / "predictions_bf16.jsonl"),
        "--base", "fake-base",
        "--bf16-checkpoint", "fake-bf16",
        "--w3-checkpoint", "fake-w3",
        "--output-dir", str(output_dir),
        "--seed", "174438191",
        *extra,
    ]


def normalize_args(argv):
    args = controlled.build_parser().parse_args(argv)
    args.models = controlled.parse_models(args.models)
    args.seeds = controlled.parse_seeds(args.seed)
    return args


def run_with_fakes(argv, engine):
    fake_vllm = SimpleNamespace(SamplingParams=FakeSamplingParams)
    with mock.patch.object(controlled, "build_engine", return_value=engine), mock.patch.object(
        controlled, "load_tokenizer", return_value=FakeTokenizer()
    ), mock.patch.dict(sys.modules, {"vllm": fake_vllm}), contextlib.redirect_stdout(
        io.StringIO()
    ), contextlib.redirect_stderr(io.StringIO()):
        return controlled.main(argv)


class ManifestAndPreflightTest(unittest.TestCase):
    def test_manifest_validation_and_lexical_cue_limits(self):
        with tempfile.TemporaryDirectory(dir="/private/tmp") as temporary:
            fixture = make_fixture(temporary)
            rows = controlled.load_manifest(fixture / "manifest.jsonl")
            self.assertEqual(controlled.validate_manifest(rows), rows)
            duplicate = [rows[0], dict(rows[0])]
            with self.assertRaisesRegex(ValueError, "Duplicate problem_id"):
                controlled.validate_manifest(duplicate)
            bad_cue = [dict(rows[0], cue="让我检查上一步。")]
            with self.assertRaisesRegex(ValueError, "cue must be an English"):
                controlled.validate_manifest(bad_cue)
            bad_rule = [dict(rows[0], rule=[])]
            with self.assertRaisesRegex(ValueError, "rule must be a JSON object"):
                controlled.validate_manifest(bad_rule)
            special = [dict(rows[0], wrong_prefix="I get x = 3. </think>")]
            with self.assertRaisesRegex(ValueError, "think special tokens"):
                controlled.validate_manifest(special)

    def test_preflight_checks_question_and_file_hashes(self):
        with tempfile.TemporaryDirectory(dir="/private/tmp") as temporary:
            fixture = make_fixture(temporary)
            output = fixture / "out"
            argv = cli_args(fixture, output, "--preflight-only")
            args = normalize_args(argv)
            state = controlled.preflight(args)
            summary = controlled.preflight_summary(state, args.seeds)
            self.assertEqual(summary["manifest_problems"], 2)
            self.assertEqual(summary["think_open_token_id"], 151667)
            self.assertEqual(
                {row["role"]: row["sha256"] for row in summary["source_files"]},
                {
                    "manifest": controlled.file_sha256(fixture / "manifest.jsonl"),
                    "prompts": controlled.file_sha256(fixture / "prompts.jsonl"),
                    "predictions": controlled.file_sha256(fixture / "predictions_bf16.jsonl"),
                },
            )
            original_hash = controlled.file_sha256(fixture / "manifest.jsonl")
            with (fixture / "manifest.jsonl").open("a", encoding="utf-8") as handle:
                handle.write("\n")
            with self.assertRaisesRegex(ValueError, "sha256 mismatch"):
                controlled.preflight(
                    normalize_args(cli_args(fixture, output, "--preflight-only", "--manifest-sha256", original_hash))
                )
            prompts = controlled.read_jsonl(fixture / "prompts.jsonl")
            prompts[0]["problem"] = "A different question?"
            write_jsonl(fixture / "prompts.jsonl", prompts)
            with self.assertRaisesRegex(ValueError, "does not exactly match"):
                controlled.preflight(normalize_args(cli_args(fixture, output, "--preflight-only")))

    def test_preflight_cli_does_not_import_gpu_libraries(self):
        with tempfile.TemporaryDirectory(dir="/private/tmp") as temporary:
            root = Path(temporary)
            fixture = make_fixture(root / "fixture")
            blocker = root / "blocker"
            blocker.mkdir()
            for module in ("vllm", "torch", "transformers"):
                (blocker / f"{module}.py").write_text(
                    f"raise AssertionError('{module} imported during preflight')\n", encoding="utf-8"
                )
            env = dict(os.environ)
            env["PYTHONPATH"] = os.pathsep.join([str(blocker), str(ROOT)])
            env["PYTHONPYCACHEPREFIX"] = str(blocker / "pycache")
            completed = subprocess.run(
                [
                    sys.executable, str(SCRIPT), *cli_args(
                        fixture, fixture / "out", "--preflight-only"
                    ),
                ],
                cwd=ROOT, env=env, text=True, capture_output=True, check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            summary = json.loads(completed.stdout)
            self.assertEqual(summary["mode"], "preflight_only")
            self.assertTrue((fixture / "out/preflight.json").exists())


class RequestConstructionTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir="/private/tmp")
        self.fixture = make_fixture(self.temporary.name)
        self.args = normalize_args(cli_args(self.fixture, self.fixture / "out"))

    def tearDown(self):
        self.temporary.cleanup()

    def requests(self):
        state = controlled.preflight(self.args)
        specs = controlled.resolve_models(self.args)
        return controlled.build_requests(state, FakeTokenizer(), specs, self.args.max_model_len)

    def test_three_conditions_share_prompt_and_avoid_double_think(self):
        requests, think_end_id = self.requests()
        self.assertEqual(think_end_id, 151645)
        self.assertEqual(len(requests), 6)
        self.assertEqual([row["condition"] for row in requests[:3]], list(controlled.CONDITIONS))
        first_problem = requests[:3]
        self.assertEqual(first_problem[0]["prefix_text"], "I get x = 2.")
        self.assertEqual(first_problem[1]["prefix_text"], "I get x = 3.")
        self.assertEqual(
            first_problem[2]["prefix_text"],
            "I get x = 3.\n\nWait, I should check the sign in my last step.",
        )
        for request in first_problem:
            self.assertEqual(request["trailing_think_open_removed"], 1)
            self.assertEqual(request["input_token_ids"].count(151667), 1)
            self.assertNotIn(151645, request["input_token_ids"])
            self.assertEqual(request["input_token_ids"][:3], [10, 20, 151667])
            self.assertEqual(request["max_new_tokens"], 1024)
            self.assertEqual(request["models"], ["bf16", "w3a16_gptq_cot"])
            self.assertEqual(request["input_id"], controlled.canonical_hash(request["input_token_ids"]))
        self.assertEqual(len({row["input_id"] for row in first_problem}), 3)

    def test_unified_budget_rejects_context_overflow(self):
        requests, _ = self.requests()
        required = max(row["input_token_count"] for row in requests) + 1024
        state = controlled.preflight(self.args)
        specs = controlled.resolve_models(self.args)
        with self.assertRaisesRegex(ValueError, "exceeding max_model_len"):
            controlled.build_requests(state, FakeTokenizer(), specs, required - 1)

    def test_model_keys_are_stable_and_checkpoint_sensitive(self):
        first = controlled.resolve_models(self.args)
        second = controlled.resolve_models(self.args)
        self.assertEqual(first, second)
        changed = normalize_args(
            cli_args(self.fixture, self.fixture / "other", "--w3-checkpoint", "different-w3")
        )
        third = controlled.resolve_models(changed)
        self.assertEqual(first[0]["model_key"], third[0]["model_key"])
        self.assertNotEqual(first[1]["model_key"], third[1]["model_key"])

    def test_output_row_recognizes_special_think_end_token(self):
        requests, _ = self.requests()
        spec = controlled.resolve_models(self.args)[0]
        output = SimpleNamespace(
            token_ids=[5, 151645, 6],
            text="reason </think>\n\\boxed{7}",
            finish_reason="length",
        )
        row = controlled.make_output_row(
            requests[0], spec, 174438191, output,
            {**controlled.SAMPLING, "seed": 174438191, "max_tokens": 1024},
        )
        self.assertEqual(row["generated_tokens"], 3)
        self.assertEqual(row["finish"], "length")
        self.assertEqual(row["finish_reason"], "length")
        self.assertTrue(row["think_end_in_token_ids"])
        self.assertTrue(row["think_end_in_completion"])
        self.assertTrue(row["think_closed"])
        self.assertEqual(row["post_think_text"], "\n\\boxed{7}")
        self.assertEqual(
            row["output_id"],
            controlled.canonical_hash(
                {"model_key": spec["model_key"], "seed": 174438191, "case_id": requests[0]["case_id"]}
            ),
        )


class FakeGenerationResumeTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir="/private/tmp")
        self.fixture = make_fixture(self.temporary.name)
        self.output = self.fixture / "out"
        self.argv = cli_args(self.fixture, self.output)

    def tearDown(self):
        self.temporary.cleanup()

    def test_fake_generation_flush_resume_and_sampling_contract(self):
        engine = FakeEngine()
        self.assertEqual(run_with_fakes(self.argv, engine), 0)
        results_path = self.output / "results.jsonl"
        rows = controlled.read_jsonl(results_path)
        self.assertEqual(len(rows), 12)
        self.assertEqual(len({row["output_id"] for row in rows}), 12)
        self.assertEqual({row["seed"] for row in rows}, {174438191})
        self.assertEqual({row["model"] for row in rows}, {"bf16", "w3a16_gptq_cot"})
        self.assertEqual({row["condition"] for row in rows}, set(controlled.CONDITIONS))
        self.assertTrue(all(row["generated_tokens"] == 2 for row in rows))
        self.assertTrue(all(row["think_closed"] for row in rows))
        self.assertEqual(len(engine.calls), 2)
        for _, params, use_tqdm in engine.calls:
            self.assertEqual(params.temperature, 0.6)
            self.assertEqual(params.top_p, 0.95)
            self.assertEqual(params.top_k, 20)
            self.assertEqual(params.seed, 174438191)
            self.assertEqual(params.max_tokens, 1024)
            self.assertTrue(use_tqdm)
        self.assertEqual(engine.calls[0][0], engine.calls[1][0])
        inputs = controlled.read_jsonl(self.output / "controlled_inputs.jsonl")
        self.assertEqual(len(inputs), 6)
        config = json.loads((self.output / "run_config.json").read_text(encoding="utf-8"))
        self.assertEqual(config["seeds"], [174438191])
        self.assertEqual(config["sampling"]["max_tokens"], 1024)
        summary = json.loads((self.output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["completed_records"], 12)
        self.assertEqual(summary["resumed_records"], 0)
        self.assertEqual(summary["remaining_records"], 0)

        before = controlled.file_sha256(results_path)
        unused_engine = FakeEngine()
        self.assertEqual(run_with_fakes(self.argv, unused_engine), 0)
        self.assertEqual(unused_engine.calls, [])
        self.assertEqual(controlled.file_sha256(results_path), before)
        summary = json.loads((self.output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["resumed_records"], 12)
        self.assertEqual(summary["newly_generated_records"], 0)

    def test_interruption_resumes_only_missing_model(self):
        interrupted = FakeEngine(fail_on_call=2)
        with self.assertRaises(SystemExit) as raised:
            run_with_fakes(self.argv, interrupted)
        self.assertEqual(raised.exception.code, 2)
        results_path = self.output / "results.jsonl"
        before = results_path.read_bytes()
        self.assertEqual(len(before.splitlines()), 6)
        resumed_engine = FakeEngine()
        self.assertEqual(run_with_fakes(self.argv, resumed_engine), 0)
        self.assertEqual(len(resumed_engine.calls), 1)
        self.assertTrue(results_path.read_bytes().startswith(before))
        summary = json.loads((self.output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["resumed_records"], 6)
        self.assertEqual(summary["newly_generated_records"], 6)
        self.assertEqual(summary["completed_records"], 12)

    def test_default_two_seed_run_uses_identical_inputs_per_model(self):
        seed_index = self.argv.index("--seed")
        argv = self.argv[:seed_index] + self.argv[seed_index + 2:]
        engine = FakeEngine()
        self.assertEqual(run_with_fakes(argv, engine), 0)
        rows = controlled.read_jsonl(self.output / "results.jsonl")
        self.assertEqual(len(rows), 24)
        self.assertEqual({row["seed"] for row in rows}, {174438191, 135725581})
        self.assertEqual(len(engine.calls), 4)
        self.assertEqual(engine.calls[0][0], engine.calls[1][0])
        self.assertEqual(engine.calls[2][0], engine.calls[3][0])
        self.assertEqual(
            [call[1].seed for call in engine.calls],
            [174438191, 135725581, 174438191, 135725581],
        )

    def test_incomplete_tail_is_discarded_before_resume(self):
        self.assertEqual(run_with_fakes(self.argv, FakeEngine()), 0)
        results_path = self.output / "results.jsonl"
        tail = b'{"output_id": "interrupted'
        with results_path.open("ab") as handle:
            handle.write(tail)
        unused_engine = FakeEngine()
        self.assertEqual(run_with_fakes(self.argv, unused_engine), 0)
        self.assertEqual(unused_engine.calls, [])
        self.assertEqual(len(results_path.read_bytes().splitlines()), 12)
        summary = json.loads((self.output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["recovered_incomplete_tail_bytes"], len(tail))

    def test_changed_seed_is_rejected_without_touching_results(self):
        self.assertEqual(run_with_fakes(self.argv, FakeEngine()), 0)
        results_path = self.output / "results.jsonl"
        before = controlled.file_sha256(results_path)
        changed = cli_args(self.fixture, self.output, "--seed", "135725581")
        with self.assertRaises(SystemExit) as raised:
            run_with_fakes(changed, FakeEngine())
        self.assertEqual(raised.exception.code, 2)
        self.assertEqual(controlled.file_sha256(results_path), before)

    def test_default_and_single_seed_parsing(self):
        self.assertEqual(controlled.parse_seeds(None), [174438191, 135725581])
        self.assertEqual(controlled.parse_seeds([174438191]), [174438191])
        with self.assertRaisesRegex(ValueError, "no duplicates"):
            controlled.parse_seeds([174438191, 174438191])


if __name__ == "__main__":
    unittest.main()
