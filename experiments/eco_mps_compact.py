"""Apple Metal entry point for the shared eager ECO compact optimizer.

The training runner should install its eager row quantizer before the forward
pass. CompactAdamW uses the native MPS FP8 cast and private MPS generator.
Run this file directly to verify the compact path on small tensors.
"""

import json

import torch
from torch import nn

import eco_memory_gate as gate
from eco_compact import CompactAdamW, FP8, MAX_FP8, _encode_rows


def check_codec(generator):
    levels = torch.arange(127, dtype=torch.uint8).view(FP8).float()
    midpoints = (levels[1:] + levels[:-1]) / 2
    perturbations = torch.randn(4096, generator=generator) * 150
    values = torch.cat((levels, -levels, midpoints, -midpoints, perturbations))
    device_values = values.to("mps")
    uniform = torch.rand(values.shape, generator=generator)
    for draws in (None, uniform):
        expected = _encode_rows(values, 1.0, draws)
        device_draws = draws.to("mps") if draws is not None else None
        actual = _encode_rows(device_values, 1.0, device_draws)
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(
            actual.view(FP8).float().cpu(), expected.view(FP8).float(), rtol=0, atol=0
        )
    return values.numel()


def check_adamw(feedback, seed, generator):
    model = nn.Sequential(gate.Projection(11, 9, bias=False)).to("mps")
    compact = CompactAdamW(model, feedback=feedback, seed=seed)
    projection = compact.projections[0]
    group = compact._groups[0]
    reference = nn.Parameter(projection.decoded_weight().cpu())
    adam = torch.optim.AdamW([reference], betas=compact.betas, eps=compact.eps,
                             weight_decay=compact.weight_decay, foreach=False)
    draws = torch.Generator(device="mps").manual_seed(seed)
    levels = torch.arange(127, dtype=torch.uint8).view(FP8).float()

    for step, lr in enumerate((1.5e-5, 1.5e-4, 3e-6), 1):
        gradient = torch.randn(reference.shape, generator=generator)
        projection.gradient.copy_(gradient)
        reference.grad = gradient
        adam.param_groups[0]["lr"] = lr
        adam.step()
        state = adam.state[reference]
        with torch.no_grad():
            raw = reference.clone()
            amax = raw.abs().amax(-1, keepdim=True)
            scale = torch.where(amax > 0, amax / MAX_FP8, 1.0)
            magnitude = (raw.abs() / scale).clamp_max(MAX_FP8)
            index = torch.searchsorted(levels, magnitude)
            lower, upper = levels[(index - 1).clamp_min(0)], levels[index]
            probability = torch.where(lower == upper, 0, (magnitude - lower) / (upper - lower))
            uniform = torch.rand(raw.shape, device="mps", generator=draws).cpu()
            candidate = torch.where(uniform < probability, upper, lower).copysign(raw)
            codes = candidate.to(FP8).view(torch.uint8)
            decoded = candidate * scale
            if feedback:
                beta1, beta2 = compact.betas
                denominator = (state["exp_avg_sq"] / (1 - beta2**step)).sqrt() + compact.eps
                coefficient = (1 - beta1**step) / lr * (1 - 1 / beta1)
                state["exp_avg"].add_((raw - decoded) * denominator, alpha=coefficient)
            reference.copy_(decoded)

        rng_state = torch.mps.get_rng_state()
        compact.step(lr)
        torch.testing.assert_close(torch.mps.get_rng_state(), rng_state, rtol=0, atol=0)
        torch.testing.assert_close(projection.codes.cpu(), codes, rtol=0, atol=0)
        torch.testing.assert_close(projection.scale.cpu(), scale, rtol=1e-6, atol=1e-11)
        torch.testing.assert_close(group.exp_avg.cpu(), state["exp_avg"], rtol=3e-4, atol=3e-6)
        torch.testing.assert_close(group.exp_avg_sq.cpu(), state["exp_avg_sq"], rtol=1e-6, atol=1e-9)


def check_training(seed, generator):
    layers = (gate.Projection(8, 16, bias=False), gate.Projection(16, 8, bias=False),
              gate.Projection(8, 3, bias=False))
    model = nn.Sequential(*layers).to("mps")
    compact = CompactAdamW(model, feedback=True, seed=seed)
    initial_weights = [p.codes.clone() for p in compact.projections]
    # Exercise a second packed view with a nonzero row offset.
    assert compact.projections[-1].codes.storage_offset() > 0

    original_quantizer = gate.row_quant
    gate.row_quant = original_quantizer.__wrapped__
    try:
        compact.zero_grad()
        for _ in range(2):
            inputs = torch.randn((5, 8), generator=generator).to("mps", torch.bfloat16)
            loss = model(inputs).float().square().mean()
            loss.backward()
    finally:
        gate.row_quant = original_quantizer

    for gradient in compact.gradients():
        assert gradient.dtype == torch.float32
        assert gradient.isfinite().all().item() and gradient.count_nonzero().item() > 0
    compact.step(0.00015)
    assert any(not torch.equal(p.codes.cpu(), old.cpu())
               for p, old in zip(compact.projections, initial_weights))
    row_scale_bytes = sum(p.scale.numel() * p.scale.element_size() for p in compact.projections)
    assert compact.target_storage_bytes == 9 * compact.target_numel + row_scale_bytes
    return compact.target_storage_bytes


def main():
    seed = 174438191
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    codec_values = check_codec(generator)
    for feedback in (True, False):
        check_adamw(feedback, seed, generator)
    stored_bytes = check_training(seed, generator)
    print(json.dumps(dict(device="mps", pytorch=str(torch.__version__),
                          codec_values=codec_values, adamw_branches=["C", "F"],
                          adamw_steps_per_branch=3, private_rng=True,
                          forward_backward_microbatches=2, target_storage_bytes=stored_bytes),
                     indent=2))


if __name__ == "__main__":
    main()
