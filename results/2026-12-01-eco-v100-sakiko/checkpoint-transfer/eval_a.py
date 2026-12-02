"""Export and load A weights for deterministic E4M3 evaluation only."""

import json
import os
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

import volta_model


PROJECTIONS = ("q", "k", "v", "o", "gate", "up", "down")


def evaluation_state(state):
    package = {k: state[k] for k in ("step", "seed", "branch", "signature", "evals")}
    package["format"] = "volta-e4m3-fixed-evaluation-operands-v1"
    weights = {}
    codes = {}
    for name, tensor in state["model"].items():
        if name.startswith("blocks.") and name.split(".")[-2] in PROJECTIONS and name.endswith(".weight"):
            amax = tensor.abs().amax(dim=-1, keepdim=True)
            scale = torch.where(amax > 0, amax / 448, 1.0)
            code = (tensor / scale).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
            codes[name.removesuffix(".weight")] = (code, scale)
        else:
            weights[name] = tensor.half() if name in ("embed.weight", "head.weight") else tensor
    package["model"] = weights
    package["projection_codes"] = codes
    return package


class FixedEvalProjection(nn.Module):
    def __init__(self, codes, scale):
        super().__init__()
        self.register_buffer("weight", (codes.view(torch.float8_e4m3fn).float() * scale).half())

    def forward(self, hidden):
        return F.linear(volta_model.row_quant(hidden, False), self.weight)


def load_evaluation_model(package, model, device):
    if package["format"] != "volta-e4m3-fixed-evaluation-operands-v1":
        raise ValueError("Unexpected evaluation package")
    for name, codes in package["projection_codes"].items():
        parent, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent), child, FixedEvalProjection(*codes))
    missing, extra = model.load_state_dict(package["model"], strict=False)
    expected = {name + ".weight" for name in package["projection_codes"]}
    if set(missing) != expected or extra:
        raise ValueError(f"Evaluation model mismatches: {missing}, {extra}")
    return model.to(device).eval()


def export(source):
    source = Path(source)
    state = torch.load(source, weights_only=True, map_location="cpu", mmap=True)
    assert state["branch"] == "A" and state["seed"] == 135725581
    step = state["step"]
    target = source.with_name(f"sakiko-V100-A-step{step}-e4m3-eval-only.pt")
    if not target.exists():
        tmp = target.with_suffix(".tmp")
        torch.save(evaluation_state(state), tmp)
        os.replace(tmp, target)
    print(json.dumps({"path":str(target),"size":target.stat().st_size,"step":step}),flush=True)


if __name__ == "__main__":
    export(sys.argv[1])
