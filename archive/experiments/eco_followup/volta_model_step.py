"""V100 model adapter for the B/D/E follow-up. Use the matching A/C/F FP16 protocol."""

from collections import defaultdict
from dataclasses import fields
import torch
from torch import nn
from torch.nn import functional as F

import volta_model
from volta_compact import MAX_BATCH_ELEMENTS
from eco_followup.projected_adamw import (
    MOMENT_BLOCK,
    ProjectionState,
    initialize,
    update,
)

BUFFERS = tuple(f.name for f in fields(ProjectionState) if f.name != "step")


class ProjectionOperand(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, scale, grad_buffer, anchor):
        ctx.grad_buffer = grad_buffer
        if scale is None:
            return volta_model.row_quant(weight, True)
        return (weight.view(torch.float8_e4m3fn).float() * scale).half()

    @staticmethod
    def backward(ctx, gradient):
        ctx.grad_buffer.add_(gradient)
        return None, None, None, None


class FollowupProjection(nn.Module):
    def __init__(self, layer, role, heads, branch, anchor):
        super().__init__()
        initial = initialize(layer.weight, role, heads, branch)
        for name in BUFFERS:
            self.register_buffer(name, getattr(initial, name))
        self.grad_buffer = torch.zeros_like(layer.weight)
        self.anchor = anchor

    def forward(self, inputs):
        w = ProjectionOperand.apply(
            self.weight, self.weight_scale, self.grad_buffer, self.anchor
        )
        return F.linear(volta_model.Quantize.apply(inputs, False), w)

    def state(self, step):
        return ProjectionState(step, **{name: getattr(self, name) for name in BUFFERS})


class FollowupAdamW:
    """Keep block boundaries per matrix and match C/F's grouped writeback RNG draws."""

    def __init__(self, model, branch, seed):
        self.branch = branch
        self.count = 0
        self.by_width = defaultdict(list)
        self.selected = {}
        self.last_diagnostics = {}
        projections = [
            (name, layer)
            for name, layer in model.named_modules()
            if isinstance(layer, volta_model.Projection)
        ]
        self.device = projections[0][1].weight.device
        self.rng = torch.Generator(device=self.device).manual_seed(seed + 1)
        anchor = torch.empty((), device=self.device, requires_grad=True)
        for name, layer in projections:
            parent, _, role = name.rpartition(".")
            block = model.get_submodule(parent)
            projected = FollowupProjection(layer, role, block.heads, branch, anchor)
            setattr(block, role, projected)
            self.by_width[layer.in_features].append((name, projected))
            if branch == "D" and block in (
                model.blocks[0],
                model.blocks[len(model.blocks) // 2],
                model.blocks[-1],
            ):
                n = layer.weight.numel() // MOMENT_BLOCK
                self.selected[name] = (
                    torch.arange(min(16, n), device=self.device) * n // min(16, n)
                ).long()

    def gradients(self):
        return [p.grad_buffer for members in self.by_width.values() for _, p in members]

    def zero_grad(self):
        torch._foreach_zero_(self.gradients())

    def draws(self, width, members):
        # CompactAdamW generates random uniforms at the same chunk boundaries,
        # including chunks that cross projection matrices.
        rows_left = sum(p.weight.shape[0] for _, p in members)
        batch = max(1, MAX_BATCH_ELEMENTS // width)
        chunk = None
        for name, p in members:
            if self.branch == "B":
                yield name, p, None
                continue
            remaining = p.weight.shape[0]
            pieces = []
            while remaining:
                if chunk is None or not chunk.shape[0]:
                    rows = min(rows_left, batch)
                    chunk = torch.rand(
                        (rows, width), device=self.device, generator=self.rng
                    )
                    rows_left -= rows
                take = min(remaining, chunk.shape[0])
                pieces.append(chunk[:take])
                chunk = chunk[take:]
                remaining -= take
            yield name, p, (pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0))

    @torch.no_grad()
    def step(self, lr):
        diagnostics = {}
        for width, members in self.by_width.items():
            for name, p, uniform in self.draws(width, members):
                samples = self.selected.get(name) if (self.count + 1) % 8 == 0 else None
                result, readings = update(
                    p.state(self.count),
                    p.grad_buffer,
                    lr,
                    uniform=uniform,
                    diagnostic_blocks=samples,
                )
                for key in BUFFERS:
                    value = getattr(result, key)
                    if value is not None:
                        setattr(p, key, value)
                if readings:
                    diagnostics[name] = {
                        k: v.detach().cpu() for k, v in readings.items()
                    }
        self.count += 1
        self.last_diagnostics = diagnostics

    def state_dict(self):
        return dict(step=self.count, rng=self.rng.get_state(), branch=self.branch)

    def load_state_dict(self, state):
        if self.branch != state["branch"]:
            raise ValueError("Optimizer branch mismatch")
        self.count = state["step"]
        self.rng.set_state(state["rng"])
