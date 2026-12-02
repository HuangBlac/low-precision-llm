"""Exercise the exact 430M matrix shapes on CPU and count live optimizer storage."""
import json
from collections import Counter

import torch
from torch import nn

from eco_compact import CompactAdamW
from eco_memory_gate import CONFIGS, Model, Projection


def storage_bytes(tensors):
    storages = {}
    for tensor in tensors:
        storage = tensor.untyped_storage()
        storages[storage.data_ptr()] = storage.nbytes()
    return sum(storages.values())


def audit(rows, cols):
    model = nn.Sequential(Projection(cols, rows, bias=False))
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-4, betas=(0.9, 0.98), eps=1e-9)
    param = model[0].weight
    param.grad = torch.ones_like(param)
    opt.step()
    source = storage_bytes([param, opt.state[param]["exp_avg"], opt.state[param]["exp_avg_sq"]])
    del opt, param
    compact = CompactAdamW(model, feedback=True, seed=174438192, compile_update=False)
    compact.gradients()[0].fill_(1.0)
    compact.step(1.5e-4)
    assert not list(model.parameters())
    # Inspect allocated buffers, excluding the training gradient and transient scratch.
    stored = storage_bytes([t for g in compact._groups for t in (g.codes, g.scale, g.exp_avg, g.exp_avg_sq)])
    assert stored == compact.target_storage_bytes == rows * cols * 9 + rows * 4
    assert source == rows * cols * 12
    return source, stored


def main():
    torch.manual_seed(174438191)
    torch.set_num_threads(4)
    with torch.device("meta"):
        model = Model(32128, *CONFIGS["430M"][:4])
    shapes = Counter(tuple(m.weight.shape) for m in model.modules() if isinstance(m, Projection))
    original = packed = 0
    rows = []
    for (out_features, in_features), count in shapes.items():
        before, after = audit(out_features, in_features)
        original += before * count
        packed += after * count
        rows.append(dict(out_features=out_features, in_features=in_features, count=count,
                         fp32_weight_moments_bytes=before, fp8_scale_moments_bytes=after))
    print(json.dumps(dict(device="cpu", torch=str(torch.__version__), shapes=rows,
                          fp32_target_MiB=original/2**20, fp8_feedback_target_MiB=packed/2**20,
                          target_storage_saved_MiB=(original-packed)/2**20), indent=2))


if __name__ == "__main__":
    main()
