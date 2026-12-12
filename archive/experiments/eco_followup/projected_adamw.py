"""Reference B/D/E updates for individual target projections.

Run from the project root with `PYTHONPATH=experiments`. The caller owns
gradient clipping and the optimizer for the model's other parameters.
"""

import math
from dataclasses import dataclass

import torch

from eco_compact import MAX_FP8, _decode_rows, _encode_rows
from eco_diagnostics import _block_grid, measure_int8_blocks


MOMENT_BLOCK = 256


@dataclass
class ProjectionState:
    step: int
    weight: torch.Tensor
    weight_scale: torch.Tensor | None
    moment: torch.Tensor
    moment_scale: torch.Tensor | None
    moment_zero: torch.Tensor | None
    variance: torch.Tensor


def variance_group_rows(projection, rows, heads):
    """Map project names to the upstream Q-Adam-mini projection groups.

    Q-Adam-mini 4a561949 leaves value projection names empty by default.
    This mapping follows its semantic groups using this model's shorter names.
    """
    if projection in ("q", "k"):
        if heads <= 0 or rows % heads:
            raise ValueError("Q/K output rows must divide evenly among heads")
        return rows // heads
    if projection == "v":
        return rows
    if projection in ("o", "gate", "up", "down"):
        return 1
    raise ValueError(f"Unknown target projection: {projection}")


def encode_moment(moment):
    blocks = moment.reshape(-1, MOMENT_BLOCK)
    scale, zero = _block_grid(blocks)
    codes = (torch.round(blocks / scale) + zero).clamp(0, 255)
    return codes.to(torch.uint8).reshape_as(moment), scale, zero


def decode_moment(state):
    if state.moment_scale is None:
        return state.moment
    codes = state.moment.reshape(-1, MOMENT_BLOCK)
    return ((codes.float() - state.moment_zero) * state.moment_scale).reshape_as(
        state.moment
    )


def decode_weight(state):
    if state.weight_scale is None:
        return state.weight
    return _decode_rows(state.weight, state.weight_scale)


def round_weight(weight, uniform=None):
    amax = weight.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0, amax / MAX_FP8, 1.0)
    return _encode_rows(weight, scale, uniform), scale


@torch.no_grad()
def initialize(weight, projection, heads, branch):
    if branch not in ("B", "D", "E"):
        raise ValueError(f"Unknown follow-up branch: {branch}")
    if weight.ndim != 2 or weight.dtype != torch.float32 or weight.numel() == 0:
        raise ValueError("Expected a nonempty FP32 projection matrix")
    if weight.numel() % MOMENT_BLOCK:
        raise ValueError("Projection size must be divisible by 256")
    rows_per_group = variance_group_rows(projection, weight.shape[0], heads)
    variance = weight.new_zeros((weight.shape[0] // rows_per_group,))
    scale = weight.abs().amax(dim=-1, keepdim=True).clamp_min(1e-20) / MAX_FP8
    codes = _encode_rows(weight, scale)
    moment = torch.zeros_like(weight)
    if branch == "E":
        moment_scale = moment_zero = None
    else:
        moment, moment_scale, moment_zero = encode_moment(moment)
    if branch == "B":
        codes, scale = _decode_rows(codes, scale), None
    return ProjectionState(0, codes, scale, moment, moment_scale, moment_zero, variance)


@torch.no_grad()
def update(
    state,
    gradient,
    lr,
    *,
    uniform=None,
    diagnostic_blocks=None,
    repair_previous=None,
    capture_repair=False,
    betas=(0.9, 0.98),
    eps=1e-9,
    weight_decay=0.1,
):
    """Apply one update using the given E4M3 random draws.

    A repair tensor, when supplied, corrects the previous decoded first
    moment before its EMA consumes the new gradient. Sampled block indices
    are relative to this projection's flattened momentum. When capture_repair
    is set, readings include the correction to pass to the next update.
    """
    if gradient.shape != state.weight.shape or gradient.dtype != torch.float32:
        raise ValueError("Gradient must match the FP32 projection shape")
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("Learning rate must be finite and positive")
    beta1, beta2 = betas
    step = state.step + 1
    bias1, bias2 = 1 - beta1**step, 1 - beta2**step
    groups = gradient.reshape(state.variance.numel(), -1)
    variance = state.variance.lerp(groups.square().mean(dim=1), 1 - beta2)
    denominator = ((variance / bias2).sqrt() + eps)[:, None]

    previous = decode_moment(state)
    if repair_previous is not None:
        if repair_previous.shape != gradient.shape:
            raise ValueError("Repair must match the projection shape")
        previous = previous + repair_previous
    moment = previous.lerp(gradient, 1 - beta1)
    group_update = moment.reshape_as(groups) / denominator
    proposed = decode_weight(state) * (1 - lr * weight_decay)
    proposed = proposed - (lr / bias1) * group_update.reshape_as(gradient)
    weight, weight_scale = proposed, None
    correction = None
    if state.weight_scale is not None:
        if uniform is None or uniform.shape != gradient.shape:
            raise ValueError("E4M3 writeback requires matching random draws")
        weight, weight_scale = round_weight(proposed, uniform)
        residual = (proposed - _decode_rows(weight, weight_scale)).reshape_as(groups)
        correction = (
            (bias1 / lr) * (1 - 1 / beta1) * denominator * residual
        ).reshape_as(gradient)

    readings = None
    if diagnostic_blocks is not None or capture_repair:
        if correction is None or state.moment_scale is None:
            raise ValueError("Block diagnostics require branch D")
        moment_blocks = moment.reshape(-1, MOMENT_BLOCK)
        correction_blocks = correction.reshape(-1, MOMENT_BLOCK)
        readings = {}
        if diagnostic_blocks is not None:
            readings.update(
                measure_int8_blocks(
                    moment_blocks[diagnostic_blocks],
                    correction_blocks[diagnostic_blocks],
                )
            )
        if capture_repair:
            readings["next_moment_repair"] = ordinary_moment_repair(
                moment_blocks, correction_blocks
            ).reshape_as(moment)
    if correction is not None:
        moment = moment + correction

    moment_scale = moment_zero = None
    if state.moment_scale is not None:
        moment, moment_scale, moment_zero = encode_moment(moment)
    state = ProjectionState(
        step, weight, weight_scale, moment, moment_scale, moment_zero, variance
    )
    return state, readings


@torch.no_grad()
def ordinary_moment_repair(moment, correction):
    """Compute the planned correction on full selected blocks before writeback."""
    if (
        moment.ndim != 2
        or moment.shape != correction.shape
        or moment.shape[1] != MOMENT_BLOCK
    ):
        raise ValueError("Expected matching [blocks, 256] tensors")
    scale_before, zero_before = _block_grid(moment)
    scale_after, zero_after = _block_grid(moment + correction)
    baseline = (
        (torch.round(moment / scale_before) + zero_before).clamp(0, 255) - zero_before
    ) * scale_before
    rescaled = (
        (torch.round(moment / scale_after) + zero_after).clamp(0, 255) - zero_after
    ) * scale_after
    ordinary = (moment != 0) & (correction.abs() <= 0.1 * moment.abs())
    selected = ordinary & (scale_after >= 2 * scale_before)
    return torch.where(selected, baseline - rescaled, 0)
