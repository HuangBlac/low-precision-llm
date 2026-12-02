"""Run with PYTHONPATH=experiments python -m unittest eco_followup.test_projected_adamw."""

import math
import unittest

import torch

from eco_followup.projected_adamw import (
    decode_moment,
    decode_weight,
    initialize,
    ordinary_moment_repair,
    update,
    variance_group_rows,
)


def reference_int8(values):
    codes, decoded = [], []
    for start in range(0, len(values), 256):
        block = values[start : start + 256]
        scale = max(max(block) - min(block), 1e-5) / 255
        zero = min(255, max(0, -round(min(block) / scale)))
        encoded = [min(255, max(0, round(value / scale) + zero)) for value in block]
        codes.extend(encoded)
        decoded.extend((value - zero) * scale for value in encoded)
    return codes, decoded


def reference_weight(proposed, draws, width):
    decoded = []
    for start in range(0, len(proposed), width):
        row = proposed[start : start + width]
        scale = max(map(abs, row)) / 448 or 1
        for value, draw in zip(row, draws[start : start + width], strict=True):
            normalized = min(448, abs(value) / scale)
            spacing = 2 ** (math.floor(math.log2(max(2**-6, normalized))) - 3)
            index = normalized / spacing
            lower = math.floor(index)
            quantized = (lower + (draw < index - lower)) * spacing
            decoded.append(math.copysign(quantized * scale, value))
    return decoded


class ProjectionUpdateTest(unittest.TestCase):
    def test_groups_and_block_geometry(self):
        width, ffn, heads = 1664, 4608, 13
        shapes = {
            "q": (width, width, 13),
            "k": (width, width, 13),
            "v": (width, width, 1),
            "o": (width, width, width),
            "gate": (ffn, width, ffn),
            "up": (ffn, width, ffn),
            "down": (width, ffn, width),
        }
        for name, (rows, columns, groups) in shapes.items():
            self.assertEqual(rows // variance_group_rows(name, rows, heads), groups)
            self.assertEqual(rows * columns % 256, 0)

    def test_b_d_e_against_scalar_reference(self):
        rng = torch.Generator().manual_seed(174438191)
        # A row boundary crosses a 256-momentum block. Q groups two rows.
        rows, columns, heads = 8, 96, 4
        weight = torch.randn((rows, columns), generator=rng) * 0.02
        states = {b: initialize(weight, "q", heads, b) for b in "BDE"}
        torch.testing.assert_close(
            decode_weight(states["B"]), decode_weight(states["D"]), atol=0, rtol=0
        )
        torch.testing.assert_close(
            decode_weight(states["D"]), decode_weight(states["E"]), atol=0, rtol=0
        )
        for step, lr in enumerate((1.5e-6, 1.5e-4, 2.3e-7), start=1):
            gradient = torch.randn((rows, columns), generator=rng) * 0.01
            draws = torch.rand((rows, columns), generator=rng)
            for branch, state in states.items():
                with self.subTest(branch=branch, step=step):
                    previous = decode_moment(state).flatten().tolist()
                    before = decode_weight(state).flatten().tolist()
                    grad = gradient.flatten().tolist()
                    expected_v = [
                        0.98 * old
                        + 0.02
                        * sum(x * x for x in grad[i : i + 2 * columns])
                        / (2 * columns)
                        for i, old in zip(
                            range(0, len(grad), 2 * columns),
                            state.variance.tolist(),
                            strict=True,
                        )
                    ]
                    denom = [math.sqrt(v / (1 - 0.98**step)) + 1e-9 for v in expected_v]
                    bias1 = 1 - 0.9**step
                    moment = [
                        0.9 * m + 0.1 * g for m, g in zip(previous, grad, strict=True)
                    ]
                    proposed = [
                        w * (1 - lr * 0.1)
                        - (lr / bias1) * m / denom[i // (2 * columns)]
                        for i, (w, m) in enumerate(zip(before, moment, strict=True))
                    ]
                    expected_w = proposed
                    if branch != "B":
                        expected_w = reference_weight(
                            proposed, draws.flatten().tolist(), columns
                        )
                        moment = [
                            m
                            + (bias1 / lr)
                            * (1 - 1 / 0.9)
                            * denom[i // (2 * columns)]
                            * (p - w)
                            for i, (m, p, w) in enumerate(
                                zip(moment, proposed, expected_w, strict=True)
                            )
                        ]
                    if branch != "E":
                        expected_codes, moment = reference_int8(moment)
                    next_state, _ = update(state, gradient, lr, uniform=draws)
                    states[branch] = next_state
                    self.assertEqual(next_state.step, step)
                    torch.testing.assert_close(
                        next_state.variance, torch.tensor(expected_v)
                    )
                    torch.testing.assert_close(
                        decode_weight(next_state).flatten(),
                        torch.tensor(expected_w),
                        atol=1e-8,
                        rtol=1e-6,
                    )
                    if branch != "E":
                        # FP32 subtraction in the feedback residual can move a
                        # value at an INT8 rounding boundary by one code.
                        actual = next_state.moment.flatten().to(torch.int16)
                        self.assertLessEqual(
                            (actual - torch.tensor(expected_codes)).abs().max(), 1
                        )
                        error = (
                            decode_moment(next_state).flatten() - torch.tensor(moment)
                        ).abs()
                        bound = next_state.moment_scale.repeat_interleave(256) + 8e-6
                        self.assertTrue(torch.all(error <= bound))
                    else:
                        torch.testing.assert_close(
                            decode_moment(next_state).flatten(),
                            torch.tensor(moment),
                            atol=8e-6,
                            rtol=4e-5,
                        )
            self.assertTrue(torch.equal(states["D"].variance, states["E"].variance))
            if step == 1:
                self.assertTrue(torch.equal(states["D"].weight, states["E"].weight))

    def test_diagnostics_and_fork(self):
        moment = torch.tensor([[1.0, -1.0] + [0.125, -0.125] * 127])
        correction = torch.zeros_like(moment)
        correction[0, 0] = 127
        repair = ordinary_moment_repair(moment, correction)
        self.assertEqual(repair[0, 0].item(), 0)
        self.assertEqual(torch.count_nonzero(repair).item(), 255)
        self.assertGreater(repair[0, 2].item(), 0)
        self.assertLess(repair[0, 3].item(), 0)

        rng = torch.Generator().manual_seed(17)
        weight = torch.randn((4, 128), generator=rng) * 0.02
        gradient = torch.randn((4, 128), generator=rng) * 0.01
        draws = torch.rand((4, 128), generator=rng)
        state = initialize(weight, "o", 1, "D")
        checkpoint, readings = update(
            state,
            gradient,
            1e-6,
            uniform=draws,
            diagnostic_blocks=[0, 1],
            capture_repair=True,
        )
        self.assertEqual(readings["spacing_ratio"].shape, (2,))
        self.assertEqual(readings["next_moment_repair"].shape, gradient.shape)
        replay, _ = update(checkpoint, gradient, 1.5e-4, uniform=draws)
        repaired, _ = update(
            checkpoint,
            gradient,
            1.5e-4,
            uniform=draws,
            repair_previous=repair.repeat(2, 1).reshape_as(gradient),
        )
        replay_again, _ = update(checkpoint, gradient, 1.5e-4, uniform=draws)
        self.assertTrue(torch.equal(replay.weight, replay_again.weight))
        self.assertTrue(torch.equal(replay.moment, replay_again.moment))
        self.assertTrue(torch.equal(replay.variance, repaired.variance))
        self.assertFalse(torch.equal(replay.moment, repaired.moment))
        self.assertEqual(checkpoint.step, 1)


if __name__ == "__main__":
    unittest.main()
