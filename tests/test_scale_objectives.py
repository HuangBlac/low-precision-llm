import math
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/eval"))
import scale_objectives


def make_row(problem_id, seed, correct, tokens, finish_reason="stop", **overrides):
    row = {
        "problem_id": problem_id,
        "seed": seed,
        "correct_complete": correct,
        "finish_reason": finish_reason,
        "think_closed": True,
        "boxed_answer": 42 if correct else 41,
        "generated_tokens": tokens,
        "token_ids": ([1, 2, 3] * tokens)[:tokens-1] + [int(correct)],
    }
    row.update(overrides)
    return row


class TestPairWeights(unittest.TestCase):
    def test_initial_scores_and_reference(self):
        self.assertEqual(scale_objectives.pair_weights(0.0, 0.0), (1.5, -1.0))
        for positive, negative in ((0.01, 0.0), (-0.01, 0.0), (0.0, 0.01), (2.0, -3.0)):
            preference = 2.0 * torch.sigmoid(torch.tensor(-100.0 * (positive - negative)))
            self.assertAlmostEqual(
                scale_objectives.pair_weights(positive, negative)[0],
                float(preference) + 0.5,
                places=6,
            )

    def test_extreme_scores_are_finite(self):
        positive, negative = scale_objectives.pair_weights(-1e6, 1e6)
        self.assertEqual((positive, negative), (2.5, -2.0))
        self.assertEqual(scale_objectives.pair_weights(1e6, -1e6), (0.5, 0.0))
        for args in ((math.nan, 0.0), (0.0, math.inf), (0.0, 0.0, 0.0), (True, 0.0)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                scale_objectives.pair_weights(*args)


class TestTokenLoss(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.hidden = torch.randn(7, 5, dtype=torch.float64, requires_grad=True)
        self.head = nn.Linear(5, 13, bias=False).double()
        self.labels = torch.tensor([12, 1, 4, 0, 8, 3, 9])
        self.teacher_hidden = torch.randn(7, 5, dtype=torch.float64, requires_grad=True)
        self.teacher_head = nn.Linear(5, 13, bias=False).double()

    def reference(self, hidden, head, labels, teacher_hidden=None, teacher_head=None, weight=None):
        weight = head.weight if weight is None else weight
        log_probs = torch.log_softmax(torch.nn.functional.linear(hidden.float(), weight.float()), dim=-1)
        if teacher_hidden is None:
            return -log_probs.gather(1, labels[:, None]).mean()
        with torch.no_grad():
            teacher_log_probs = torch.log_softmax(
                torch.nn.functional.linear(teacher_hidden.float(), teacher_head.weight.float()), dim=-1
            )
        return (teacher_log_probs.exp() * (teacher_log_probs - log_probs)).sum(dim=-1).mean()

    def test_nll_matches_direct_full_vocab_backward(self):
        expected = self.reference(self.hidden, self.head, self.labels)
        expected_hidden_grad, expected_weight_grad = torch.autograd.grad(
            expected, (self.hidden, self.head.weight)
        )
        actual = scale_objectives.token_loss(self.hidden, self.head, self.labels, chunk=1)
        actual.backward()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(self.hidden.grad, expected_hidden_grad)
        torch.testing.assert_close(self.head.weight.grad, expected_weight_grad)

    def test_kl_matches_direct_full_vocab_backward(self):
        expected = self.reference(
            self.hidden, self.head, self.labels, self.teacher_hidden, self.teacher_head
        )
        expected_hidden_grad, expected_weight_grad = torch.autograd.grad(
            expected, (self.hidden, self.head.weight)
        )
        actual = scale_objectives.token_loss(
            self.hidden, self.head, self.labels, self.teacher_hidden, self.teacher_head, chunk=3
        )
        actual.backward()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(self.hidden.grad, expected_hidden_grad)
        torch.testing.assert_close(self.head.weight.grad, expected_weight_grad)
        self.assertIsNone(self.teacher_hidden.grad)
        self.assertIsNone(self.teacher_head.weight.grad)

    def test_chunk_sizes_match_full_backward(self):
        for teacher in (False, True):
            kwargs = {"teacher_hidden": self.teacher_hidden, "teacher_head": self.teacher_head} if teacher else {}
            reference = self.reference(self.hidden, self.head, self.labels, **kwargs)
            reference_grads = torch.autograd.grad(reference, (self.hidden, self.head.weight))
            for chunk in (1, 2, 3, 7, 128):
                with self.subTest(teacher=teacher, chunk=chunk):
                    actual = scale_objectives.token_loss(self.hidden, self.head, self.labels, chunk=chunk, **kwargs)
                    actual_grads = torch.autograd.grad(actual, (self.hidden, self.head.weight))
                    torch.testing.assert_close(actual, reference)
                    for actual_grad, reference_grad in zip(actual_grads, reference_grads):
                        torch.testing.assert_close(actual_grad, reference_grad)

    def test_checkpoint_recomputes_chunks(self):
        with mock.patch.object(scale_objectives, "_chunk_loss", wraps=scale_objectives._chunk_loss) as chunk_loss:
            scale_objectives.token_loss(self.hidden, self.head, self.labels, chunk=3).backward()
            self.assertEqual(chunk_loss.call_count, 6)
        with torch.no_grad(), mock.patch.object(
            scale_objectives, "_chunk_loss", wraps=scale_objectives._chunk_loss
        ) as chunk_loss:
            scale_objectives.token_loss(self.hidden, self.head, self.labels, chunk=3)
            self.assertEqual(chunk_loss.call_count, 3)

    def test_fp32_log_softmax_with_low_precision_inputs(self):
        half_hidden = self.hidden.detach().half().requires_grad_()
        half_head = nn.Linear(5, 13, bias=False).half()
        half_head.weight.data.copy_(self.head.weight.detach())
        actual = scale_objectives.token_loss(half_hidden, half_head, self.labels, chunk=2)
        expected = self.reference(
            half_hidden.detach(), self.head, self.labels,
            weight=half_head.weight.detach().double(),
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.backward()
        self.assertEqual(half_hidden.grad.dtype, torch.float16)

    def test_preference_direct_backward_matches_pair_weights(self):
        positive_delta = torch.tensor(0.0, requires_grad=True)
        negative_delta = torch.tensor(0.0, requires_grad=True)
        positive_weight, negative_weight = scale_objectives.pair_weights(
            positive_delta.item(), negative_delta.item()
        )
        positive = scale_objectives.token_loss(self.hidden, self.head, self.labels, chunk=2)
        negative = scale_objectives.token_loss(self.hidden, self.head, self.labels, chunk=4)
        combined = positive_weight * positive + negative_weight * negative
        combined.backward()
        actual_hidden_grad = self.hidden.grad.clone()
        actual_weight_grad = self.head.weight.grad.clone()
        self.hidden.grad = None
        self.head.weight.grad = None
        reference_positive = self.reference(self.hidden, self.head, self.labels)
        reference_negative = self.reference(self.hidden, self.head, self.labels)
        (positive_weight * reference_positive + negative_weight * reference_negative).backward()
        torch.testing.assert_close(actual_hidden_grad, self.hidden.grad)
        torch.testing.assert_close(actual_weight_grad, self.head.weight.grad)

    def test_no_grad_returns_scalar(self):
        with torch.no_grad():
            actual = scale_objectives.token_loss(
                self.hidden, self.head, self.labels, self.teacher_hidden, self.teacher_head, chunk=3
            )
            expected = self.reference(
                self.hidden, self.head, self.labels, self.teacher_hidden, self.teacher_head
            )
        self.assertEqual(actual.ndim, 0)
        self.assertFalse(actual.requires_grad)
        torch.testing.assert_close(actual, expected)

    def test_rejects_invalid_inputs(self):
        for kwargs in (
            {"chunk": 0}, {"chunk": 1.5}, {"teacher_hidden": self.teacher_hidden},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                scale_objectives.token_loss(self.hidden, self.head, self.labels, **kwargs)
        with self.assertRaises(ValueError):
            scale_objectives.token_loss(self.hidden, nn.Linear(5, 13), self.labels)
        with self.assertRaises(ValueError):
            scale_objectives.token_loss(self.hidden, self.head, torch.full((7,), 13))
        with self.assertRaises(ValueError):
            scale_objectives.token_loss(self.hidden[:0], self.head, self.labels[:0])


class TestSelectPairs(unittest.TestCase):
    def test_nearest_length_ratio_and_common_prefix(self):
        positive = make_row("p", 100, True, 100)
        negative = make_row("p", 200, False, 110, token_ids=[1, 2, 9, 3, 4] * 22)
        farther = make_row("p", 300, False, 400, token_ids=[1, 2, 3, 4, 5] * 80)
        pairs = scale_objectives.select_pairs([farther, negative, positive])
        self.assertEqual(pairs, [(positive, negative, 2)])

    def test_ratio_distance_differs_from_absolute_length_distance(self):
        positive = make_row("p", 1, True, 100)
        absolute_closest = make_row("p", 2, False, 40)
        ratio_closest = make_row("p", 3, False, 160)
        self.assertEqual(
            scale_objectives.select_pairs([positive, absolute_closest, ratio_closest])[0][:2],
            (positive, ratio_closest),
        )

    def test_ties_use_seed_pair_order_and_problem_input_order(self):
        first_positive = make_row("first", 20, True, 10)
        first_negative = make_row("first", 10, False, 10)
        second_positive = make_row("second", 40, True, 10)
        second_negative = make_row("second", 30, False, 10)
        rows = [first_negative, second_positive, second_negative, first_positive]
        self.assertEqual(
            scale_objectives.select_pairs(rows),
            [(first_positive, first_negative, 9), (second_positive, second_negative, 9)],
        )

    def test_excludes_unfinished_unclosed_missing_or_noninteger_answers(self):
        valid_positive = make_row("p", 1, True, 5)
        valid_negative = make_row("p", 2, False, 5)
        invalid = [
            make_row("p", 3, True, 5, finish_reason="length"),
            make_row("p", 4, True, 5, think_closed=False),
            make_row("p", 5, True, 5, boxed_answer=None),
            make_row("p", 6, True, 5, boxed_answer=3.0),
            make_row("p", 7, True, 5, boxed_answer=True),
            make_row("p", 8, True, 5, boxed_answer="4.2"),
        ]
        self.assertEqual(scale_objectives.select_pairs(invalid + [valid_negative, valid_positive]), [
            (valid_positive, valid_negative, 4)
        ])
        self.assertEqual(scale_objectives.select_pairs(invalid + [valid_positive]), [])

    def test_accepts_signed_integer_string_answers(self):
        positive = make_row("p", 1, True, 2, boxed_answer=" -42 ")
        negative = make_row("p", 2, False, 2, boxed_answer="+41")
        self.assertEqual(scale_objectives.select_pairs([positive, negative])[0][:2], (positive, negative))

    def test_rejects_duplicate_seeds_and_invalid_tokens(self):
        row = make_row("p", 1, True, 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            scale_objectives.select_pairs([row, dict(row)])
        with self.assertRaises(ValueError):
            scale_objectives.select_pairs([make_row("p", True, True, 2)])


if __name__ == "__main__":
    unittest.main()
