"""Check the Linux ECO environment and the V100 kernels used by the experiment."""

import argparse
import json
import platform
import re
from contextlib import nullcontext

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="check the installed Linux wheel without a GPU")
    parser.add_argument("--image", action="store_true", help="check the provider's PyTorch 2.5 CUDA 12.4 image")
    args = parser.parse_args()
    device = "cpu" if args.cpu else "cuda"
    assert platform.system() == "Linux" and platform.machine() == "x86_64"
    if args.image:
        assert platform.python_version_tuple()[:2] == ("3", "12"), platform.python_version()
        assert re.fullmatch(r"2\.5\.\d+(?:\+.*)?", torch.__version__), torch.__version__
        assert torch.version.cuda == "12.4", torch.version.cuda
    else:
        assert torch.__version__ == "2.7.1+cu118" and torch.version.cuda == "11.8"
    # The public get_arch_list returns an empty list when the driver is absent.
    archs = torch._C._cuda_getArchFlags().split()
    assert "sm_70" in archs, archs

    report = dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                  numpy=np.__version__, architectures=archs, device=device,
                  profile="provider-image" if args.image else "cu118")
    if not args.cpu:
        assert torch.cuda.is_available(), "CUDA is unavailable"
        props = torch.cuda.get_device_properties(0)
        assert (props.major, props.minor) == (7, 0) and "V100" in props.name, props.name
        report.update(device=props.name, compute_capability=f"{props.major}.{props.minor}",
                      total_memory_bytes=props.total_memory)

    known = torch.from_numpy(np.array([-448, -1, -2**-9, 0, 2**-9, 0.125, 1, 448], dtype=np.float32)).to(device)
    encoded = known.to(torch.float8_e4m3fn).view(torch.uint8)
    assert encoded.tolist() == [0xFE, 0xB8, 0x81, 0, 1, 0x20, 0x38, 0x7E]
    torch.testing.assert_close(encoded.view(torch.float8_e4m3fn).float(), known, atol=0, rtol=0)

    torch.manual_seed(174438191)
    norm = nn.RMSNorm(128, device=device)
    projection = nn.Linear(128, 3 * 128, bias=False, device=device)
    optimizer = torch.optim.AdamW([*norm.parameters(), *projection.parameters()], fused=not args.cpu)
    inputs = torch.randn(1, 2, 64, 128, device=device)
    precision = nullcontext() if args.cpu else torch.autocast("cuda", dtype=torch.float16)
    with precision:
        query, key, value = projection(norm(inputs)).chunk(3, dim=-1)
        attended = F.scaled_dot_product_attention(query, key, value, is_causal=True)
    assert attended.dtype == (torch.float32 if args.cpu else torch.float16)
    loss = attended.float().square().mean()
    loss.backward()
    assert bool(torch.isfinite(projection.weight.grad).all())
    optimizer.step()
    assert bool(torch.isfinite(projection.weight).all())
    assert set(optimizer.state[projection.weight]) == {"step", "exp_avg", "exp_avg_sq"}
    print(json.dumps(dict(report, attention_dtype=str(attended.dtype), loss=loss.item()), sort_keys=True))


if __name__ == "__main__":
    main()
