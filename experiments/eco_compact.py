"""Compact E4M3 projection weights and FP32 AdamW state for ECO branches C and F."""

import math
from collections import defaultdict

import torch
from torch import nn
from torch.nn import functional as F

from eco_memory_gate import Projection, Quantize


FP8 = torch.float8_e4m3fn
MAX_FP8 = 448
# Bound the random buffer and the compiled update's intermediate tensors.
MAX_BATCH_ELEMENTS = 1 << 22


def _encode_rows(weight, scale, uniform=None):
    normalized = (weight / scale).clamp(-MAX_FP8, MAX_FP8)
    if uniform is not None:
        magnitude = normalized.abs()
        spacing = torch.exp2(torch.floor(torch.log2(magnitude.clamp_min(2**-6))) - 3)
        index = magnitude / spacing
        lower = index.floor()
        normalized = normalized.sign() * (lower + (uniform < index - lower)) * spacing
    return normalized.to(FP8).view(torch.uint8)


def _decode_rows(codes, scale):
    return codes.view(FP8).float() * scale


def _compute_weight(codes, scale):
    return _decode_rows(codes, scale).to(torch.bfloat16)


_compiled_compute_weight = torch.compile(_compute_weight, fullgraph=True)


class _ProjectionWeight(torch.autograd.Function):
    @staticmethod
    def forward(ctx, codes, scale, gradient, anchor):
        ctx.gradient = gradient
        decode = _compiled_compute_weight if codes.is_cuda else _compute_weight
        return decode(codes, scale)

    @staticmethod
    def backward(ctx, gradient):
        # Linear backward produces BF16, as in Projection. In-place add casts
        # each microbatch gradient to FP32 before accumulation into the view.
        ctx.gradient.add_(gradient)
        return None, None, None, None


class CompactProjection(nn.Module):
    def __init__(self, codes, scale, gradient, anchor):
        super().__init__()
        self.out_features, self.in_features = codes.shape
        self.register_buffer("codes", codes)
        self.register_buffer("scale", scale)
        self.gradient = gradient
        self._anchor = anchor

    def decoded_weight(self):
        """Return an FP32 copy of the authoritative E4M3 weight for diagnostics."""
        return _decode_rows(self.codes, self.scale)

    def forward(self, x):
        weight = _ProjectionWeight.apply(self.codes, self.scale, self.gradient, self._anchor)
        return F.linear(Quantize.apply(x, False), weight)


def _adamw_update(codes, scale, gradient, exp_avg, exp_avg_sq, uniform, hyperparameters,
                  beta1, beta2, eps, weight_decay, feedback):
    lr, bias1, bias2 = hyperparameters.unbind()
    moment = exp_avg.lerp(gradient, 1 - beta1)
    variance = exp_avg_sq * beta2 + gradient.square() * (1 - beta2)
    denominator = (variance / bias2).sqrt() + eps
    proposed = _decode_rows(codes, scale) * (1 - lr * weight_decay)
    proposed = proposed - (lr / bias1) * (moment / denominator)

    amax = proposed.abs().amax(dim=-1, keepdim=True)
    next_scale = torch.where(amax > 0, amax / MAX_FP8, 1.0)
    next_codes = _encode_rows(proposed, next_scale, uniform)
    if feedback:
        residual = proposed - _decode_rows(next_codes, next_scale)
        moment = moment + (bias1 / lr) * (1 - 1 / beta1) * denominator * residual

    codes.copy_(next_codes)
    scale.copy_(next_scale)
    exp_avg.copy_(moment)
    exp_avg_sq.copy_(variance)


_compiled_adamw_update = torch.compile(_adamw_update, fullgraph=True)


class _Group:
    def __init__(self, rows, width, device):
        self.codes = torch.empty((rows, width), device=device, dtype=torch.uint8)
        self.scale = torch.empty((rows, 1), device=device, dtype=torch.float32)
        self.gradient = torch.zeros((rows, width), device=device, dtype=torch.float32)
        self.exp_avg = None
        self.exp_avg_sq = None
        rows_per_batch = max(1, MAX_BATCH_ELEMENTS // width)
        self.batches = tuple(slice(start, min(start + rows_per_batch, rows))
                             for start in range(0, rows, rows_per_batch))

    def initialize_moments(self):
        if self.exp_avg is None:
            self.exp_avg = torch.zeros_like(self.gradient)
            self.exp_avg_sq = torch.zeros_like(self.gradient)


class CompactAdamW:
    """Replace Model's Projection weights with row-scaled E4M3 and update them.

    Move the model to its training device before construction. Non-projection
    parameters remain available through model.parameters() for the caller's
    AdamW. Include gradients() in the same gradient norm and clipping pass.
    """

    @torch.no_grad()
    def __init__(self, model, *, feedback, seed, compile_update=None,
                 betas=(0.9, 0.98), eps=1e-9, weight_decay=0.1):
        self.feedback = feedback
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
        targets = [(name, layer) for name, layer in model.named_modules()
                   if isinstance(layer, Projection)]
        if not targets:
            raise ValueError("Model must contain at least one Projection")

        device = targets[0][1].weight.device
        shapes = defaultdict(list)
        for index, (name, layer) in enumerate(targets):
            if layer.bias is not None or layer.weight.dtype != torch.float32 or layer.weight.device != device:
                raise ValueError("Expected bias-free FP32 projections on one device")
            shapes[layer.in_features].append((index, name, layer))

        self._groups = []
        self._step = 0
        self._device = device
        self._generator = torch.Generator(device=device).manual_seed(seed)
        self._hyperparameters = torch.empty(3, device=device, dtype=torch.float32)
        if compile_update is None:
            compile_update = device.type == "cuda"
        self._update = _compiled_adamw_update if compile_update else _adamw_update

        anchor = torch.empty((), device=device, requires_grad=True)
        self.projections = [None] * len(targets)
        for width, members in shapes.items():
            group = _Group(sum(layer.out_features for _, _, layer in members), width, device)
            self._groups.append(group)
            offset = 0
            for index, name, layer in members:
                rows = slice(offset, offset + layer.out_features)
                projection = CompactProjection(group.codes[rows], group.scale[rows],
                                               group.gradient[rows], anchor)
                # Identical FP32 scale and nearest encoding to the branch A initialization.
                scale = layer.weight.abs().amax(-1, keepdim=True).clamp_min(1e-20) / MAX_FP8
                projection.scale.copy_(scale)
                projection.codes.copy_(_encode_rows(layer.weight, scale))
                projection.train(layer.training)
                parent, _, key = name.rpartition(".")
                setattr(model.get_submodule(parent), key, projection)
                self.projections[index] = projection
                offset = rows.stop

        self.target_numel = sum(group.codes.numel() for group in self._groups)
        self._max_batch_elements = max(
            (batch.stop - batch.start) * group.codes.size(1)
            for group in self._groups for batch in group.batches
        )

    @property
    def target_storage_bytes(self):
        """Live bytes for packed weights, row scales, and allocated moments."""
        return sum(tensor.numel() * tensor.element_size()
                   for group in self._groups
                   for tensor in (group.codes, group.scale, group.exp_avg, group.exp_avg_sq)
                   if tensor is not None)

    def gradients(self):
        return [projection.gradient for projection in self.projections]

    @torch.no_grad()
    def zero_grad(self):
        for group in self._groups:
            group.gradient.zero_()

    @torch.no_grad()
    def step(self, lr):
        """Apply a clipped, accumulated gradient with the current AdamW learning rate."""
        if not math.isfinite(lr) or lr <= 0:
            raise ValueError("Compact AdamW requires a positive finite learning rate")
        self._step += 1
        beta1, beta2 = self.betas
        host_scalars = torch.tensor((lr, 1 - beta1**self._step, 1 - beta2**self._step),
                                    device="cpu", dtype=torch.float32)
        self._hyperparameters.copy_(host_scalars, non_blocking=True)

        scratch = torch.empty(self._max_batch_elements, device=self._device, dtype=torch.float32)
        for group in self._groups:
            group.initialize_moments()
            width = group.codes.size(1)
            for rows in group.batches:
                elements = (rows.stop - rows.start) * width
                uniform = scratch[:elements].view(-1, width)
                torch.rand(uniform.shape, generator=self._generator, out=uniform)
                self._update(group.codes[rows], group.scale[rows], group.gradient[rows],
                             group.exp_avg[rows], group.exp_avg_sq[rows], uniform,
                             self._hyperparameters, beta1, beta2, self.eps, self.weight_decay,
                             self.feedback)
