"""Check the compact ECO branches against the original CPU model and AdamW."""

import argparse
import copy
import json

import torch
from torch import nn
from torch.nn import functional as F

import eco_memory_gate as gate
from eco_compact import (
    CompactAdamW,
    _adamw_update,
    _compiled_adamw_update,
    _compiled_compute_weight,
    _compute_weight,
)


def assert_exact(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def check_model():
    torch.manual_seed(174438191)
    base_model = gate.Model(vocab=200, layers=2, width=128, heads=1, ffn=256)
    c_model, f_model = copy.deepcopy(base_model), copy.deepcopy(base_model)
    c = CompactAdamW(c_model, feedback=True, seed=42)
    f = CompactAdamW(f_model, feedback=False, seed=42)
    target = [layer.weight for layer in base_model.modules() if isinstance(layer, gate.Projection)]
    target_ids = {id(weight) for weight in target}
    others = [weight for weight in base_model.parameters() if id(weight) not in target_ids]
    assert sum(p.numel() for p in c_model.parameters()) + c.target_numel == sum(
        p.numel() for p in base_model.parameters()
    )

    with torch.no_grad():
        for weight, c_projection, f_projection in zip(target, c.projections, f.projections):
            scale = weight.abs().amax(-1, keepdim=True).clamp_min(1e-20) / 448
            weight.copy_((weight / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale)
            assert_exact(c_projection.decoded_weight(), weight)
            assert_exact(f_projection.decoded_weight(), weight)

    # Use the existing quantization formula without its CPU compilation startup.
    row_quant = gate.row_quant
    gate.row_quant = row_quant.__wrapped__
    try:
        for _ in range(3):
            chunk = torch.randint(200, (513,))
            outputs = []
            for model in (base_model, c_model, f_model):
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    logits = model(chunk[:-1][None])
                    loss = F.cross_entropy(logits.flatten(0, 1), chunk[1:]) / 3
                loss.backward()
                outputs.append(logits.detach())
            for output in outputs[1:]:
                assert_exact(output, outputs[0])
    finally:
        gate.row_quant = row_quant

    for weight, c_grad, f_grad in zip(target, c.gradients(), f.gradients()):
        assert_exact(c_grad, weight.grad)
        assert_exact(f_grad, weight.grad)
    for weight, c_weight, f_weight in zip(others, c_model.parameters(), f_model.parameters()):
        assert_exact(c_weight.grad, weight.grad)
        assert_exact(f_weight.grad, weight.grad)

    global_rng = torch.random.get_rng_state()
    c.step(0.0003)
    f.step(0.0003)
    assert_exact(torch.random.get_rng_state(), global_rng)
    for c_projection, f_projection in zip(c.projections, f.projections):
        assert_exact(c_projection.codes, f_projection.codes)
        assert_exact(c_projection.scale, f_projection.scale)
    for c_group, f_group in zip(c._groups, f._groups):
        assert_exact(c_group.exp_avg_sq, f_group.exp_avg_sq)
    assert any(not torch.equal(c_group.exp_avg, f_group.exp_avg)
               for c_group, f_group in zip(c._groups, f._groups))

    row_scale_bytes = sum(projection.scale.numel() * 4 for projection in c.projections)
    assert c.target_storage_bytes == c.target_numel * 9 + row_scale_bytes
    c.zero_grad()
    assert all(gradient.count_nonzero().item() == 0 for gradient in c.gradients())
    return dict(microbatches=3, tokens_per_microbatch=512, logits_exact=True, gradients_exact=True,
                first_writeback_exact_across_c_and_f=True, private_rng=True,
                target_weights=c.target_numel, compact_weight_and_moment_bytes=c.target_storage_bytes)


def check_reference():
    torch.manual_seed(121)
    learning_rates = (1.5e-5, 1.5e-4, 3e-6)
    # Enumerate all nonnegative, finite E4M3 codes. The production kernel instead
    # computes the distance between adjacent values from the binary exponent.
    levels = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    for feedback in (False, True):
        model = nn.Sequential(gate.Projection(11, 9, bias=False))
        compact = CompactAdamW(model, feedback=feedback, seed=888)
        generator = torch.Generator().manual_seed(888)
        projection = compact.projections[0]
        reference = nn.Parameter(projection.decoded_weight())
        adam = torch.optim.AdamW([reference], betas=(0.9, 0.98), eps=1e-9,
                                 weight_decay=0.1, foreach=False)
        for step, lr in enumerate(learning_rates, 1):
            gradient = torch.randn_like(reference)
            projection.gradient.copy_(gradient)
            reference.grad = gradient
            adam.param_groups[0]["lr"] = lr
            adam.step()
            state = adam.state[reference]
            with torch.no_grad():
                raw = reference.clone()
                scale = raw.abs().amax(-1, keepdim=True) / 448
                uniform = torch.rand(raw.shape, generator=generator)
                magnitude = (raw.abs() / scale).clamp_max(448)
                index = torch.searchsorted(levels, magnitude.contiguous())
                lower, upper = levels[(index - 1).clamp_min(0)], levels[index]
                probability = torch.where(lower == upper, 0, (magnitude - lower) / (upper - lower))
                candidate = torch.where(uniform < probability, upper, lower).copysign(raw)
                codes = candidate.to(torch.float8_e4m3fn).view(torch.uint8)
                decoded = candidate * scale
                if feedback:
                    denominator = (state["exp_avg_sq"] / (1 - 0.98**step)).sqrt().add_(1e-9)
                    coefficient = (1 - 0.9**step) / lr * (1 - 1 / 0.9)
                    state["exp_avg"].add_((raw - decoded) * denominator, alpha=coefficient)
                reference.copy_(decoded)

            compact.step(lr)
            group = compact._groups[0]
            assert_exact(projection.codes, codes)
            torch.testing.assert_close(projection.scale, scale, rtol=1e-6, atol=1e-11)
            torch.testing.assert_close(group.exp_avg, state["exp_avg"], rtol=3e-4, atol=3e-6)
            torch.testing.assert_close(group.exp_avg_sq, state["exp_avg_sq"], rtol=1e-6, atol=1e-9)
    return dict(branches=["C", "F"], learning_rates=learning_rates, codes_exact=True,
                scales_and_moments_within_tolerance=True)


def check_inductor():
    torch.manual_seed(1234)
    gradient = torch.randn(3, 32)
    weight = torch.randn_like(gradient) * 0.02
    scale = weight.abs().amax(-1, keepdim=True) / 448
    codes = (weight / scale).to(torch.float8_e4m3fn).view(torch.uint8)
    assert_exact(_compiled_compute_weight(codes, scale), _compute_weight(codes, scale))

    tensors = (codes, scale, gradient, torch.zeros_like(gradient), torch.zeros_like(gradient),
               torch.rand_like(gradient), torch.tensor([0.0003, 0.1, 0.02]))
    for feedback in (False, True):
        eager = [tensor.clone() for tensor in tensors]
        compiled = [tensor.clone() for tensor in tensors]
        parameters = (0.9, 0.98, 1e-9, 0.1, feedback)
        _adamw_update(*eager, *parameters)
        _compiled_adamw_update(*compiled, *parameters)
        assert_exact(eager[0], compiled[0])
        torch.testing.assert_close(eager[1], compiled[1], rtol=2e-6, atol=1e-11)
        torch.testing.assert_close(eager[3], compiled[3], rtol=2e-4, atol=1e-6)
        torch.testing.assert_close(eager[4], compiled[4], rtol=2e-6, atol=1e-11)
    return dict(branches=["C", "F"], decode_exact=True, codes_exact=True,
                scales_and_moments_within_tolerance=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile", action="store_true", help="Also compare CPU Inductor with eager")
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = dict(device="cpu", pytorch=str(torch.__version__),
                  model=check_model(), adamw_reference=check_reference())
    if args.compile:
        result["inductor"] = check_inductor()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
