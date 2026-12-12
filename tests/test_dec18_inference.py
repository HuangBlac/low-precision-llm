"""CPU tests for Dec 18 frozen inputs, prompts, sampling, and layer-16 patching."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval import dec18_common as common
from scripts.eval import run_dec18_a as run_a
from scripts.eval import run_dec18_b as run_b
from scripts.eval import verify_dec18_outputs as verify_outputs


class FakeTokenizer:
    eos_token_id = 2

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        assert tokenize is False and add_generation_prompt and enable_thinking
        return "<chat>" + messages[0]["content"] + "</chat>"

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return [ord(character) % 7 + 3 for character in text]

    def decode(self, token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        assert skip_special_tokens is False and clean_up_tokenization_spaces is False
        return "".join(str(token) for token in token_ids)


class FrozenInputTest(unittest.TestCase):
    def make_freeze(self, directory):
        pilot = Path(directory)
        a_rows = [
            {
                "id": f"a{index}",
                "question": "question",
                "answer": "1",
                "original": "original",
                "correct": "correct",
                "paraphrase": "paraphrase",
            }
            for index in range(12)
        ]
        b_rows = [
            {"id": f"b{index}", "question": "question", "prefix": "prefix", "reference": "reference"}
            for index in range(24)
        ]
        for name, rows in (("A.jsonl", a_rows), ("B.jsonl", b_rows)):
            (pilot / name).write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
        lines = [
            f"{common.file_sha256(pilot / name)}  {name}"
            for name in ("A.jsonl", "B.jsonl")
        ]
        (pilot / "FROZEN.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return pilot

    def test_freeze_hash_and_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            pilot = self.make_freeze(directory)
            hashes = common.verify_frozen_inputs(pilot, ("A.jsonl", "B.jsonl"))
            self.assertEqual(len(common.load_a_rows(pilot / "A.jsonl")), 12)
            self.assertEqual(len(common.load_b_rows(pilot / "B.jsonl")), 24)
            self.assertEqual(set(hashes), {"A.jsonl", "B.jsonl"})

    def test_tampering_and_missing_freeze_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            pilot = self.make_freeze(directory)
            with (pilot / "A.jsonl").open("a", encoding="utf-8") as handle:
                handle.write("{}\n")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                common.verify_frozen_inputs(pilot, ("A.jsonl",))
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "Missing freeze signal"):
                common.verify_frozen_inputs(Path(directory), ("A.jsonl",))


class PromptAndResumeTest(unittest.TestCase):
    def test_prompt_uses_original_template_and_preserves_prefix(self):
        tokenizer = FakeTokenizer()
        prompt = common.build_prompt(tokenizer, "question", "prefix")
        self.assertTrue(prompt.startswith("<chat>question\n\n"))
        self.assertIn(common.INSTRUCTION, prompt)
        self.assertTrue(prompt.endswith("</chat><think>\nprefix"))

    def test_request_seed_is_shared_across_conditions(self):
        first = common.derive_request_seed("same-id", common.SEEDS[0])
        second = common.derive_request_seed("same-id", common.SEEDS[0])
        other_id = common.derive_request_seed("other-id", common.SEEDS[0])
        other_seed = common.derive_request_seed("same-id", common.SEEDS[1])
        self.assertEqual(first, second)
        self.assertNotEqual(first, other_id)
        self.assertNotEqual(first, other_seed)

    def test_append_resume_and_input_hash_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "outputs.jsonl"
            input_hash = "a" * 64
            common.append_jsonl(path, {"id": "x", "condition": "w3", "seed": 1, "input_sha256": input_hash})
            common.append_jsonl(path, {"id": "x", "condition": "w3", "seed": 2, "input_sha256": input_hash})
            self.assertEqual(len(common.load_completed(path, input_hash)), 2)
            with self.assertRaisesRegex(ValueError, "different frozen input"):
                common.load_completed(path, "b" * 64)

    def test_a_request_builder_covers_all_groups(self):
        rows = [
            {
                "id": "a",
                "question": "question",
                "answer": "1",
                "original": "original",
                "correct": "correct",
                "paraphrase": "paraphrase",
            }
        ]
        requests = run_a.build_requests(rows, FakeTokenizer(), 32768, 16384)
        self.assertEqual([request["condition"] for request in requests], list(run_a.CONDITIONS))
        self.assertTrue(all(request["max_tokens"] == 16384 for request in requests))

    def test_a_conditions_have_identical_batch_partitions(self):
        rows = [
            {
                "id": f"a{index}", "question": "question", "answer": "1",
                "original": "original", "correct": "correct", "paraphrase": "paraphrase",
            }
            for index in range(12)
        ]
        requests = run_a.build_requests(rows, FakeTokenizer(), 32768, 16384)
        for condition in run_a.CONDITIONS:
            selected = [request for request in requests if request["condition"] == condition]
            self.assertEqual(len(selected), 12)
            self.assertEqual(
                [len(selected[start : start + 8]) for start in range(0, len(selected), 8)],
                [8, 4],
            )


class TinyLayerModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = SimpleNamespace(layers=[nn.Identity() for _ in range(18)])
        self.layer17_inputs = []
        self.model.layers[17].register_forward_pre_hook(
            lambda _module, inputs: self.layer17_inputs.append(inputs[0].detach().clone())
        )

    def forward(self, hidden):
        for layer in self.model.layers:
            hidden = layer(hidden)
        return hidden


class Layer16PatchTest(unittest.TestCase):
    def test_donor_replaces_only_real_prefix_positions(self):
        model = TinyLayerModel()
        hidden = torch.zeros(2, 4, 3)
        donor = torch.ones_like(hidden) * 5
        mask = torch.tensor([[0, 0, 1, 1], [0, 1, 1, 1]])
        with common.patch_layer16_output(model, donor=donor, attention_mask=mask) as stats:
            output = model(hidden)
        self.assertEqual(stats["calls"], 1)
        self.assertEqual(stats["max_abs_diff"], 5.0)
        self.assertTrue(torch.equal(model.layer17_inputs[0][0, 2:], donor[0, 2:]))
        self.assertTrue(torch.equal(model.layer17_inputs[0][0, :2], hidden[0, :2]))
        expected = torch.where(mask.bool().unsqueeze(-1), donor, hidden)
        self.assertTrue(torch.equal(output, expected))

    def test_self_writeback_is_exact_and_hook_is_removed(self):
        model = TinyLayerModel()
        hidden = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)
        with common.capture_layer16_output(model) as captured:
            baseline = model(hidden)
        self.assertEqual(len(captured), 1)
        with common.patch_layer16_output(model, donor=captured[0]) as stats:
            writeback = model(hidden)
        self.assertTrue(torch.equal(baseline, writeback))
        self.assertEqual(stats["max_abs_diff"], 0.0)
        with common.patch_layer16_output(model, donor=captured[0]) as stats:
            pass
        self.assertEqual(stats["calls"], 0)


class TinyGenerateModel(nn.Module):
    def __init__(self, eos_after_first=False):
        super().__init__()
        self.model = SimpleNamespace(layers=[nn.Identity() for _ in range(18)])
        self.generation_config = SimpleNamespace(eos_token_id=2)
        self.eos_after_first = eos_after_first

    def forward(self, input_ids, past_key_values=None, attention_mask=None, use_cache=False):
        past_length = 0 if past_key_values is None else past_key_values
        for layer in self.model.layers:
            layer(input_ids)
        logits = torch.full((input_ids.shape[0], input_ids.shape[1], 4), -10.0)
        token = 2 if self.eos_after_first and past_length else 1
        logits[:, :, token] = 10.0
        return SimpleNamespace(logits=logits, past_key_values=past_length + input_ids.shape[1])


class SamplingAndDecodeTest(unittest.TestCase):
    def test_sampler_matches_transformers_warpers_and_random_stream(self):
        from transformers.generation.logits_process import (
            TemperatureLogitsWarper,
            TopKLogitsWarper,
            TopPLogitsWarper,
        )

        logits = torch.randn(4, 100, generator=torch.Generator().manual_seed(19))
        seeds = [11, 12, 13, 14]
        actual = common.sample_from_logits(
            logits, [torch.Generator().manual_seed(seed) for seed in seeds]
        )
        input_ids = torch.zeros(4, 1, dtype=torch.long)
        scores = TemperatureLogitsWarper(0.6)(input_ids, logits)
        scores = TopKLogitsWarper(20)(input_ids, scores)
        scores = TopPLogitsWarper(0.95)(input_ids, scores)
        probabilities = torch.softmax(scores, dim=-1)
        expected = torch.cat(
            [
                torch.multinomial(
                    probabilities[row_index], 1,
                    generator=torch.Generator().manual_seed(seed),
                )
                for row_index, seed in enumerate(seeds)
            ]
        )
        self.assertTrue(torch.equal(actual, expected))

    def test_sampler_is_deterministic_per_generator(self):
        logits = torch.tensor([[3.0, 2.0, 1.0], [1.0, 3.0, 2.0]])
        first = common.sample_from_logits(
            logits,
            [torch.Generator().manual_seed(11), torch.Generator().manual_seed(12)],
        )
        second = common.sample_from_logits(
            logits,
            [torch.Generator().manual_seed(11), torch.Generator().manual_seed(12)],
        )
        self.assertTrue(torch.equal(first, second))

    def test_decode_stops_on_eos_and_does_not_repatch(self):
        model = TinyGenerateModel(eos_after_first=True)
        tokenizer = FakeTokenizer()
        requests = [{"id": "x", "token_ids": [3, 4]}]
        logits = torch.zeros(1, 4)
        logits[0, 1] = 10
        results = run_b.generate_from_prefill(
            model,
            tokenizer,
            requests,
            logits,
            2,
            torch.ones(1, 2, dtype=torch.long),
            common.SEEDS[0],
            256,
        )
        self.assertEqual(results[0]["token_ids"], [1, 2])
        self.assertEqual(results[0]["finish_reason"], "stop")
        self.assertEqual(results[0]["layer16_decode_calls"], 1)

    def test_output_verifier_checks_coverage_and_self_writeback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_hash = "a" * 64
            a_records = []
            for index in range(12):
                for condition in run_a.CONDITIONS:
                    for seed in common.SEEDS:
                        a_records.append(
                            {
                                "id": f"a{index}", "condition": condition, "seed": seed,
                                "input_sha256": input_hash, "model": "w3a16_gptq_cot",
                                "backend": "native-humming", "rng_seed": seed,
                                "token_ids": [1], "generated_tokens": 1,
                                "finish_reason": "stop", "max_tokens": 16384,
                                "prompt_tokens": 10,
                            }
                        )
            a_path = root / "A.jsonl"
            a_path.write_text("".join(json.dumps(record) + "\n" for record in a_records))
            self.assertEqual(
                len(verify_outputs.verify_a(a_path, input_hash, [f"a{index}" for index in range(12)])),
                72,
            )
            b_records = []
            for index in range(24):
                for condition in run_b.CONDITIONS:
                    for seed in common.SEEDS:
                        b_records.append(
                            {
                                "id": f"b{index}", "condition": condition, "seed": seed,
                                "input_sha256": input_hash, "model": "w3a16_gptq_cot_dequantized",
                                "backend": "hf-eager", "rng_seed": seed,
                                "token_ids": [1], "generated_tokens": 1,
                                "finish_reason": "stop", "max_tokens": 256,
                                "layer_index": 16, "patch_scope": "prefill_real_prefix_positions_only",
                                "prefill_layer16_calls": 0 if condition == "w3" else 1,
                                "decode_layer16_calls": 0,
                                "self_writeback_logits_equal": True if condition == "w3_writeback" else None,
                                "self_writeback_decode_matches_w3": True if condition == "w3_writeback" else None,
                            }
                        )
            b_path = root / "B.jsonl"
            b_path.write_text("".join(json.dumps(record) + "\n" for record in b_records))
            self.assertEqual(
                len(verify_outputs.verify_b(b_path, input_hash, [f"b{index}" for index in range(24)])),
                144,
            )


if __name__ == "__main__":
    unittest.main()
