"""Learning-rate schedule and sampled INT8 block diagnostics for the ECO experiment."""

import math

import torch


def lr_factor(step: int) -> float:
    """Return the fraction of the peak learning rate for a 1-based update."""
    if not 1 <= step <= 640:
        raise ValueError("step must be in [1, 640]")
    if step <= 64:
        return 0.01 + 0.99 * (step - 1) / 63
    if step <= 320:
        return 1.0
    if step <= 512:
        return 0.02 + 0.49 * (1 + math.cos(math.pi * (step - 320) / 192))
    return 0.02


def _block_grid(values):
    lower, upper = torch.aminmax(values, dim=-1, keepdim=True)
    spacing = (upper - lower).clamp_min(1e-5) / 255
    zero = (-torch.round(lower / spacing)).clamp(0, 255)
    return spacing, zero


def _round_trip(values, spacing, zero):
    proposed = torch.round(values / spacing) + zero
    codes = proposed.clamp(0, 255)
    reconstructed = (codes - zero) * spacing
    clipped = proposed.ne(codes)
    at_endpoint = (codes == 0) | (codes == 255)
    return reconstructed, clipped, at_endpoint


def _ratio(numerator, denominator):
    # Mark undefined measurements so empty blocks stay out of aggregate statistics.
    return torch.where(denominator != 0, numerator / denominator, float("nan"))


@torch.no_grad()
def measure_int8_blocks(moment: torch.Tensor, correction: torch.Tensor):
    """Measure matched float32 blocks before the non-embedding INT8 momentum write.

    Pass the same sampled blocks to both inputs, with one complete quantization
    block per row. All outputs have one value per block and stay on the input device.
    The function is read-only and draws no random numbers.
    """
    if moment.ndim != 2 or moment.shape != correction.shape:
        raise ValueError("expected two matching [blocks, block_size] tensors")
    if moment.shape[1] == 0:
        raise ValueError("block_size must be positive")
    moment = moment.float()
    correction = correction.float()
    injected = moment + correction
    spacing_before, zero_before = _block_grid(moment)
    spacing_after, zero_after = _block_grid(injected)

    baseline, _, _ = _round_trip(moment, spacing_before, zero_before)
    rescaled, _, _ = _round_trip(moment, spacing_after, zero_after)
    written, clipped, endpoint = _round_trip(injected, spacing_after, zero_after)
    # Hold moment fixed and vary only the grid on coordinates with small corrections.
    ordinary = (moment != 0) & (correction.abs() <= 0.1 * moment.abs())
    retained_before = ordinary & (baseline != 0)
    new_zeros = retained_before & (rescaled == 0)
    ordinary_energy = (moment.square() * ordinary).sum(dim=-1)
    before_error = ((baseline - moment).square() * ordinary).sum(dim=-1)
    grid_error = ((rescaled - moment).square() * ordinary).sum(dim=-1)
    written_increment = written - rescaled
    correction_energy = correction.square().sum(dim=-1)
    absmax_before = moment.abs().amax(dim=-1)
    absmax_after = injected.abs().amax(dim=-1)
    return {
        "absmax_before": absmax_before,
        "absmax_after": absmax_after,
        "absmax_ratio": _ratio(absmax_after, absmax_before),
        "spacing_before": spacing_before.squeeze(-1),
        "spacing_after": spacing_after.squeeze(-1),
        "spacing_ratio": (spacing_after / spacing_before).squeeze(-1),
        "zero_point_before": zero_before.squeeze(-1),
        "zero_point_after": zero_after.squeeze(-1),
        "ordinary_count": ordinary.sum(dim=-1),
        "retained_before_count": retained_before.sum(dim=-1),
        "new_zero_count": new_zeros.sum(dim=-1),
        "new_zero_fraction": _ratio(new_zeros.sum(dim=-1), retained_before.sum(dim=-1)),
        "ordinary_relative_mse_before": _ratio(before_error, ordinary_energy),
        "ordinary_relative_mse_rescaled": _ratio(grid_error, ordinary_energy),
        "written_clip_fraction": clipped.float().mean(dim=-1),
        "written_endpoint_fraction": endpoint.float().mean(dim=-1),
        "compensation_projection": _ratio(
            (written_increment * correction).sum(dim=-1), correction_energy
        ),
    }


if __name__ == "__main__":
    # Calibration example with a single outlier and 254 unaffected small coordinates.
    moment = torch.tensor([[1.0, -1.0] + [0.125, -0.125] * 127])
    correction = torch.zeros_like(moment)
    correction[0, 0] = 127
    readings = measure_int8_blocks(moment, correction)
    for name, value in readings.items():
        print(f"{name}: {value.item():.8g}")
