"""Compare exact FP16 operands, RNG advancement and complete optimizer updates."""

import argparse
import json
import numpy as np
import torch
import train as pilot
from reference_cache import ReferenceGrid


def test(device):
    torch.set_num_threads(1)
    torch.manual_seed(pilot.SEED)
    original = pilot.network.row_quant
    grid = ReferenceGrid()

    def rng_equal(a, b):
        assert torch.equal(a[0], b[0])
        if device.type == "cuda":
            assert torch.equal(a[1], b[1])

    inputs = [
        torch.randn((1664, 1664), device=device),
        torch.randn((256, 512), device=device),
    ]
    special = torch.cat(
        (
            torch.zeros(1, device=device),
            torch.arange(127, dtype=torch.uint8, device=device)
            .view(torch.float8_e4m3fn)
            .float(),
        )
    )
    inputs.append(torch.stack((special, -special)))
    count = 0
    for w in inputs:
        start = pilot.rng_state(device)
        expected = [original(w, True) for _ in range(8)]
        end = pilot.rng_state(device)
        pilot.reset_rng(device, start)
        for want in expected:
            got = grid(w, True)
            assert torch.equal(got.view(torch.int16), want.view(torch.int16))
            count += want.numel()
        rng_equal(end, pilot.rng_state(device))
        grid.clear()
    data = np.arange(321, dtype=np.int64) % 128

    def trial(cached):
        model, opt, compact = pilot.setup("A", device, tiny=True)
        losses = []
        try:
            pilot.network.row_quant = grid if cached else original
            for n in range(1, 4):
                grid.clear()
                losses.append(
                    pilot.update(
                        model,
                        opt,
                        compact,
                        data,
                        device,
                        n,
                        128.0,
                        length=16,
                        microbatches=2,
                    )
                )
        finally:
            pilot.network.row_quant = original
            grid.clear()
        tensors = list(model.state_dict().values())
        for state in opt.state.values():
            tensors += list(state.values())
        return losses, [v.detach().cpu() for v in tensors], pilot.rng_state(device)

    a, t, ra = trial(False)
    b, u, rb = trial(True)
    assert a == b
    assert all(torch.equal(x, y) for x, y in zip(t, u, strict=True))
    rng_equal(ra, rb)
    return dict(
        device=str(device),
        pytorch=str(torch.__version__),
        bitwise_operand_comparisons=count,
        equal_updates=3,
        parameters_and_moments_checked=len(t),
        equal_rng=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cpu", "cuda"], required=True)
    a = p.parse_args()
    print(json.dumps(test(torch.device(a.device))))
