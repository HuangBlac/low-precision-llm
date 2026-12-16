import copy
import math
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/eval"))
import scale_c2
import train_w3_scale as train


class TestC2Choices(unittest.TestCase):
    def test_resolve_final_choice_and_keep_original_box(self):
        question = r"$\textbf {(D)}\ 1260 \qquad \textbf {(E)}\ 1680$"
        row = dict(finish_reason="stop", think_closed=True, answer="1680", token_ids=[42])
        for letter, expected in (("E", "correct"), ("D", "natural_wrong")):
            vocab = {42: r"</think> \boxed{1680} \boxed{" + letter + "}"}
            self.assertEqual(scale_c2.classify_trajectory(row, vocab, problem=question),
                             (expected, letter))
        self.assertEqual(scale_c2.choice_value(r"$\text{(D) } 73\quad \text{(E) } 74$", "D"), "73")

    def test_unresolved_choice_is_not_a_negative(self):
        for problem in ("", r"\text{(A)} 1\quad \text{(A)} 2$", r"\text{(A)} 7.5$"):
            with self.assertRaises(ValueError):
                scale_c2.choice_value(problem, "A")


class TestC2Weight(unittest.TestCase):
    def test_matches_direct_softplus_autograd(self):
        beta = 50.0
        neg_weight = 0.3
        for delta_val in (-0.5, -0.05, 0.0, 0.02, 0.5):
            ref_nll = 0.4
            nll = torch.tensor(ref_nll - delta_val, dtype=torch.float64, requires_grad=True)
            r = ref_nll - nll
            loss_pos = torch.nn.functional.softplus(-beta * r) / beta
            grad_pos = torch.autograd.grad(loss_pos, nll)[0].item()
            self.assertAlmostEqual(
                scale_c2.c2_weight(delta_val, True, beta=beta, neg_weight=neg_weight),
                grad_pos,
                places=7,
            )
            loss_neg = neg_weight * torch.nn.functional.softplus(beta * r) / beta
            grad_neg = torch.autograd.grad(loss_neg, nll)[0].item()
            self.assertAlmostEqual(
                scale_c2.c2_weight(delta_val, False, beta=beta, neg_weight=neg_weight),
                grad_neg,
                places=7,
            )

    def test_bounded_extremes_and_validation(self):
        self.assertEqual(scale_c2.c2_weight(0.0, True), 0.5)
        self.assertAlmostEqual(scale_c2.c2_weight(0.0, False), -0.15)
        self.assertEqual(scale_c2.c2_weight(1e6, True), 0.0)
        self.assertEqual(scale_c2.c2_weight(-1e6, True), 1.0)
        self.assertEqual(scale_c2.c2_weight(-1e6, False), 0.0)
        self.assertAlmostEqual(scale_c2.c2_weight(1e6, False), -0.3)
        for bad in ((math.nan, True), (0.0, 1), (0.0, True, 0.0), (0.0, False, 50.0, -0.1)):
            with self.assertRaises(ValueError):
                scale_c2.c2_weight(*bad)


class TestC2Batches(unittest.TestCase):
    def test_length_matching_and_balance(self):
        positives = [
            {"id": f"p{i}", "length": l, "prompt": [1, 2], "tokens": [3] * l}
            for i, l in enumerate([10, 20, 30, 50, 90, 100])
        ]
        negatives = [
            {"id": f"n{i}", "length": l, "prompt": [1, 2], "tokens": [4] * l}
            for i, l in enumerate([11, 52, 95])
        ]
        b1 = scale_c2.build_c2_batches(positives, negatives, seed=174438191, epochs=2, negs_per_batch=2)
        b2 = scale_c2.build_c2_batches(positives, negatives, seed=174438191, epochs=2, negs_per_batch=2)
        self.assertEqual(b1, b2)
        self.assertEqual(len(b1), 4)  # 2 batches per epoch * 2 epochs
        for batch in b1:
            self.assertEqual(len(batch["positives"]), len(batch["negatives"]))
            for pos, neg in zip(batch["positives"], batch["negatives"]):
                self.assertLessEqual(abs(pos["length"] - neg["length"]), 5)


class TestC2Training(unittest.TestCase):
    def test_end_to_end_c2_update_and_1pct_export(self):
        torch.manual_seed(174438191)
        cfg = Qwen3Config(
            vocab_size=64,
            hidden_size=128,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=64,
            attention_dropout=0.0,
        )
        model = Qwen3ForCausalLM(cfg).eval().requires_grad_(False)
        proj = model.model.layers[0].mlp.down_proj
        initial = proj.weight.abs().amax(1, keepdim=True) / 3
        codes = torch.round(proj.weight / initial).to(torch.int8)
        layer = train.ScaleLinear(codes, initial, max_rel=0.01)
        model.model.layers[0].mlp.down_proj = layer
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
        groups = {"proj.weight_scale": layer}

        positives = [
            {"id": "p0", "length": 4, "prompt": [2, 3], "tokens": [4, 5, 6, 7]},
            {"id": "p1", "length": 5, "prompt": [2, 3], "tokens": [4, 5, 6, 7, 8]},
            {"id": "p2", "length": 6, "prompt": [2, 3], "tokens": [4, 5, 6, 7, 8, 9]},
        ]
        negatives = [
            {"id": "n0", "length": 4, "prompt": [2, 3], "tokens": [9, 8, 7, 6]},
            {"id": "n1", "length": 5, "prompt": [2, 3], "tokens": [9, 8, 7, 6, 5]},
            {"id": "n2", "length": 6, "prompt": [2, 3], "tokens": [9, 8, 7, 6, 5, 4]},
        ]
        batches = scale_c2.build_c2_batches(positives, negatives, epochs=2, negs_per_batch=2)
        logs = []
        meta = scale_c2.train_c2(model, groups, batches, logs.append, lr=2e-4, grad_clip=0.5, max_rel=0.01)
        self.assertEqual(len(logs), 4)
        self.assertEqual(meta["updates"], 4)
        self.assertGreater(logs[0]["norm"], 0.0)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            save_file({"proj.weight_scale": initial, "fixed": codes}, root / "model.safetensors")
            info = train.export(root, root / "export", groups, max_rel=0.01)
            self.assertGreater(info["changed"], 0)
            exported = load_file(root / "export/model.safetensors")
            self.assertTrue(torch.equal(exported["fixed"], codes))
            ratio = exported["proj.weight_scale"].float() / initial.float()
            self.assertTrue(torch.all((ratio >= 0.99 - 1e-5) & (ratio <= 1.01 + 1e-5)))


if __name__ == "__main__":
    unittest.main()
