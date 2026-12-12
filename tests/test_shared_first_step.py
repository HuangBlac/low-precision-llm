"""CPU-only tests for shared-prefix first-step generation and resume."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval import run_shared_first_step as shared
from scripts.eval.run_vllm_overthinking import INSTRUCTION


class FakeTokenizer:
    all_special_ids = [151645, 151667, 151643]
    all_special_tokens = ["</think>", "<think>", "<|im_end|>"]

    def __init__(self, template_with_think=False):
        self.template_with_think = template_with_think
        self.messages = []

    def get_vocab(self):
        return {"<think>": 151667, "</think>": 151645, "<|im_end|>": 151643}

    def apply_chat_template(self, messages, **kwargs):
        self.messages.append(messages)
        prompt = (
            "<|im_start|>user\n"
            + messages[0]["content"]
            + "<|im_end|>\n<|im_start|>assistant\n"
        )
        return prompt + ("<think>\n\n" if self.template_with_think else "")

    def encode(self, text, add_special_tokens=False):
        if add_special_tokens:
            raise AssertionError("Prompt and prefix encoding must disable added special tokens")
        if text == "BAD":
            return [151645]
        return [ord(character) for character in text]


class FakeSamplingParams:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class FakeEngine:
    def __init__(self, fail_on_call=None):
        self.fail_on_call = fail_on_call
        self.calls = []

    def generate(self, prompt_inputs, sampling_params, use_tqdm):
        self.calls.append((prompt_inputs, sampling_params))
        if len(self.calls) == self.fail_on_call:
            raise RuntimeError("injected batch failure")
        outputs = []
        for index, prompt_input in enumerate(prompt_inputs):
            token_ids = [151667, 900 + len(self.calls), 151645]
            output = SimpleNamespace(
                token_ids=token_ids,
                text="<think>\nstep</think>\n\\boxed{1}",
                finish_reason="stop",
            )
            outputs.append(
                SimpleNamespace(
                    prompt_token_ids=prompt_input["prompt_token_ids"],
                    outputs=[output],
                )
            )
        return outputs


def write_manifest(directory, rows):
    path = Path(directory) / "manifest.jsonl"
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path, shared.file_sha256(path)


def manifest_rows(count):
    return [
        {
            "problem_id": f"problem-{index}",
            "question": f"What is {index} + 1?",
            "prefix": f"I get {index + 1}.",
        }
        for index in range(count)
    ]


def cli_args(manifest, manifest_sha256, output, *extra):
    return [
        "--manifest", str(manifest),
        "--sha256", manifest_sha256,
        "--base", "fake-base",
        "--checkpoint", "fake-checkpoint",
        "--model", "bf16",
        "--seed", "7",
        "--out", str(output),
        "--batch-size", "2",
        *extra,
    ]


def run_with_fakes(argv, engine, tokenizer=None):
    fake_vllm = SimpleNamespace(SamplingParams=FakeSamplingParams)
    with mock.patch.object(shared, "build_engine", return_value=engine), mock.patch.object(
        shared, "load_tokenizer", return_value=tokenizer or FakeTokenizer()
    ), mock.patch.dict(sys.modules, {"vllm": fake_vllm}), contextlib.redirect_stdout(
        io.StringIO()
    ), contextlib.redirect_stderr(io.StringIO()):
        return shared.main(argv)


def read_predictions(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


class SharedFirstStepTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir="/private/tmp")
        self.directory = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_manifest_hash_and_prompt_construction(self):
        rows = manifest_rows(1)
        path, manifest_sha256 = write_manifest(self.directory, rows)
        loaded, actual_sha256 = shared.load_manifest(path, manifest_sha256)
        self.assertEqual(actual_sha256, manifest_sha256)
        with self.assertRaisesRegex(ValueError, "sha256 mismatch"):
            shared.load_manifest(path, "0" * 64)
        tokenizer = FakeTokenizer(template_with_think=True)
        request = shared.build_requests(loaded, tokenizer, 256, 18432)[0]
        input_ids = request["input_token_ids"]
        prefix_ids = tokenizer.encode(rows[0]["prefix"], add_special_tokens=False)
        self.assertEqual(input_ids.count(151667), 1)
        self.assertEqual(input_ids[-len(prefix_ids) - 2 : -len(prefix_ids)], [151667, 10])
        self.assertEqual(input_ids[-len(prefix_ids) :], prefix_ids)
        self.assertEqual(request["prompt_tokens"], len(input_ids))
        self.assertEqual(request["input_sha256"], shared.sha256_ids(input_ids))
        self.assertTrue(tokenizer.messages[0][0]["content"].endswith(INSTRUCTION))

    def test_rejects_special_prefix_and_context_overflow(self):
        for prefix, message in (("<think>", "special tokens"), ("BAD", "special tokens")):
            path, manifest_sha256 = write_manifest(
                self.directory, [dict(manifest_rows(1)[0], prefix=prefix)]
            )
            rows, _ = shared.load_manifest(path, manifest_sha256)
            with self.assertRaisesRegex(ValueError, message):
                shared.build_requests(rows, FakeTokenizer(), 256, 18432)
        path, manifest_sha256 = write_manifest(self.directory, manifest_rows(1))
        rows, _ = shared.load_manifest(path, manifest_sha256)
        request = shared.build_requests(rows, FakeTokenizer(), 256, 18432)[0]
        with self.assertRaisesRegex(ValueError, "exceeding max_model_len"):
            shared.build_requests(rows, FakeTokenizer(), 256, request["prompt_tokens"] + 255)

    def test_generation_writes_required_schema_and_config(self):
        path, manifest_sha256 = write_manifest(self.directory, manifest_rows(2))
        output = self.directory / "condition"
        engine = FakeEngine()
        self.assertEqual(run_with_fakes(cli_args(path, manifest_sha256, output), engine), 0)
        predictions = read_predictions(output / "predictions.jsonl")
        self.assertEqual(len(predictions), 2)
        self.assertEqual(
            set(predictions[0]),
            {
                "problem_id", "model", "seed", "prompt_tokens", "input_sha256",
                "output", "generated_tokens", "finish_reason", "token_ids",
            },
        )
        self.assertIn("<think>", predictions[0]["output"])
        self.assertEqual(predictions[0]["token_ids"], [151667, 901, 151645])
        params = engine.calls[0][1]
        self.assertEqual(params.temperature, 0.6)
        self.assertEqual(params.top_p, 0.95)
        self.assertEqual(params.top_k, 20)
        self.assertEqual(params.max_tokens, 256)
        self.assertFalse(params.skip_special_tokens)
        config = shared.read_json(output / "run_config.json")
        summary = shared.read_json(output / "summary.json")
        self.assertEqual(config["manifest"]["sha256"], manifest_sha256)
        self.assertEqual(summary["num_predictions"], 2)
        self.assertEqual(summary["finish_reason_counts"], {"stop": 2})
        self.assertEqual(summary["run_fingerprint"], config["run_fingerprint"])

    def test_failed_batch_and_partial_tail_resume_without_duplicates(self):
        path, manifest_sha256 = write_manifest(self.directory, manifest_rows(3))
        output = self.directory / "condition"
        argv = cli_args(path, manifest_sha256, output)
        with self.assertRaisesRegex(RuntimeError, "injected batch failure"):
            run_with_fakes(argv, FakeEngine(fail_on_call=2))
        predictions_path = output / "predictions.jsonl"
        self.assertEqual(len(read_predictions(predictions_path)), 2)
        with predictions_path.open("ab") as handle:
            handle.write(b'{"problem_id":')
        resumed_engine = FakeEngine()
        self.assertEqual(run_with_fakes(argv, resumed_engine), 0)
        predictions = read_predictions(predictions_path)
        self.assertEqual(len(predictions), 3)
        self.assertEqual(len({row["problem_id"] for row in predictions}), 3)
        self.assertEqual(len(resumed_engine.calls), 1)
        self.assertEqual(len(resumed_engine.calls[0][0]), 1)
        summary = shared.read_json(output / "summary.json")
        self.assertEqual(summary["resumed_predictions"], 2)
        self.assertGreater(summary["recovered_partial_bytes"], 0)
        complete_engine = FakeEngine()
        self.assertEqual(run_with_fakes(argv, complete_engine), 0)
        self.assertEqual(complete_engine.calls, [])
        self.assertEqual(len(read_predictions(predictions_path)), 3)

    def test_rejects_mismatched_config_and_prediction_input(self):
        path, manifest_sha256 = write_manifest(self.directory, manifest_rows(1))
        output = self.directory / "condition"
        argv = cli_args(path, manifest_sha256, output)
        self.assertEqual(run_with_fakes(argv, FakeEngine()), 0)
        mismatched_engine = FakeEngine()
        with self.assertRaisesRegex(ValueError, "run_config.json does not match"):
            run_with_fakes(cli_args(path, manifest_sha256, output, "--seed", "8"), mismatched_engine)
        self.assertEqual(mismatched_engine.calls, [])
        predictions_path = output / "predictions.jsonl"
        rows = read_predictions(predictions_path)
        rows[0]["input_sha256"] = "0" * 64
        predictions_path.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
        tampered_engine = FakeEngine()
        with self.assertRaisesRegex(ValueError, "input_sha256 mismatch"):
            run_with_fakes(argv, tampered_engine)
        self.assertEqual(tampered_engine.calls, [])


if __name__ == "__main__":
    unittest.main()
