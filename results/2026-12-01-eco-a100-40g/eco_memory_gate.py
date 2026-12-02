"""Measure branch A of the ECO experiment on a single GPU."""
import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from eco_diagnostics import lr_factor


# Layers, model width, attention heads, SwiGLU width, peak learning rate.
CONFIGS = {
    "30M": (6, 640, 5, 1792, 0.0012),
    "50M": (7, 768, 6, 2048, 0.0012),
    "100M": (8, 1024, 8, 2816, 0.0006),
    "200M": (10, 1280, 10, 3584, 0.0003),
    "430M": (13, 1664, 13, 4608, 0.00015),
    "800M": (16, 2048, 16, 5632, 0.000075),
    "1700M": (20, 2688, 21, 7168, 0.0000375),
    "3200M": (28, 3072, 24, 8192, 0.000075),
}


@torch.compile(fullgraph=True)
def row_quant(x, stochastic):
    values = x.float()
    amax = values.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0, amax / 448, 1.0)
    v = (values / scale).clamp(-448, 448)
    if stochastic:
        mag = v.abs()
        spacing = torch.exp2((torch.floor(torch.log2(mag.clamp_min(2**-6))) - 3))
        index = mag / spacing
        low = index.floor()
        v = v.sign() * (low + (torch.rand_like(mag) < index - low)) * spacing
    return (v.to(torch.float8_e4m3fn).float() * scale).to(torch.bfloat16)


class Quantize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, stochastic):
        return row_quant(x, stochastic)

    @staticmethod
    def backward(ctx, gradient):
        return gradient, None


class Projection(nn.Linear):
    def forward(self, x):
        return F.linear(Quantize.apply(x, False), Quantize.apply(self.weight, True))


class Block(nn.Module):
    def __init__(self, width, heads, ffn):
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v, self.o = [Projection(width, width, bias=False) for _ in range(4)]
        self.gate, self.up = [Projection(width, ffn, bias=False) for _ in range(2)]
        self.down = Projection(ffn, width, bias=False)
        self.norm1, self.norm2 = nn.RMSNorm(width, eps=1e-5), nn.RMSNorm(width, eps=1e-5)

    def forward(self, x, cos, sin):
        a = self.norm1(x).to(torch.bfloat16)
        def heads(y):
            return y.view(y.size(0), y.size(1), self.heads, 128).transpose(1, 2)
        def rotate(y):
            left, right = y.chunk(2, dim=-1)
            return torch.cat((left*cos-right*sin, left*sin+right*cos), dim=-1)
        attention = F.scaled_dot_product_attention(rotate(heads(self.q(a))), rotate(heads(self.k(a))), heads(self.v(a)), is_causal=True)
        x = x + self.o(attention.transpose(1, 2).reshape_as(x))
        a = self.norm2(x).to(torch.bfloat16)
        return x + self.down(F.silu(self.gate(a))*self.up(a))


class Model(nn.Module):
    def __init__(self, vocab, layers, width, heads, ffn):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList(Block(width, heads, ffn) for _ in range(layers))
        self.norm = nn.RMSNorm(width, eps=1e-5)
        self.head = nn.Linear(width, vocab, bias=False)
        freq = torch.outer(torch.arange(512), 10000 ** (-torch.arange(0, 128, 2)/128))
        self.register_buffer("cos", freq.cos().bfloat16())
        self.register_buffer("sin", freq.sin().bfloat16())
        with torch.no_grad():
            for p in self.parameters():
                if p.ndim == 2:
                    p.normal_(0, 0.02)

    def forward(self, tokens):
        x = self.embed(tokens).to(torch.bfloat16)
        for block in self.blocks:
            x = block(x, self.cos, self.sin)
        return self.head(self.norm(x))


def snapshot_process():
    cmd = ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"]
    return subprocess.check_output(cmd, text=True).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tokens", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--vocab", type=int, default=32128)
    parser.add_argument("--size", choices=CONFIGS, default="200M")
    args = parser.parse_args()
    layers, width, heads, ffn, peak_lr = CONFIGS[args.size]
    args.output.mkdir(parents=True, exist_ok=False)
    tokens = np.load(args.tokens, mmap_mode="r")
    assert len(tokens) >= 8193
    torch.manual_seed(174438191)
    model = Model(args.vocab, layers, width, heads, ffn).cuda()
    target = [layer.weight for layer in model.modules() if isinstance(layer, Projection)]
    # Project in FP32 to avoid an extra BF16 cast of the common initial grid.
    with torch.no_grad():
        for p in target:
            scale = p.abs().amax(-1, keepdim=True).clamp_min(1e-20) / 448
            p.copy_((p/scale).clamp(-448,448).to(torch.float8_e4m3fn).float()*scale)
    optim = torch.optim.AdamW(
        [{"params":[p for p in model.parameters() if p.ndim==2], "weight_decay":0.1},
         {"params":[p for p in model.parameters() if p.ndim==1], "weight_decay":0.0}],
        betas=(0.9,0.98), eps=1e-9, fused=True)
    samples = []
    for step in (1,2):
        optim.zero_grad(set_to_none=True)
        if step==2:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        losses = []
        for micro in range(8):
            start = ((step-1)*8+micro)*512
            chunk = torch.from_numpy(np.array(tokens[start:start+513], dtype=np.int64)).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(chunk[:-1][None])
                loss = F.cross_entropy(logits.flatten(0,1), chunk[1:])
            del logits
            if step==2 and micro==1:
                torch.cuda.synchronize()
                samples.append(dict(when="after_second_micro_forward", allocated=torch.cuda.memory_allocated(),
                                    reserved=torch.cuda.memory_reserved(), processes=snapshot_process()))
            (loss / 8).backward()
            losses.append(loss.detach())
        for group in optim.param_groups:
            group["lr"] = peak_lr * lr_factor(step)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        torch.cuda.synchronize()
        print(json.dumps(dict(step=step, loss=torch.stack(losses).mean().item(), grad_norm=norm.item())),flush=True)
        assert torch.isfinite(norm)
    samples.append(dict(when="after_second_update", allocated=torch.cuda.memory_allocated(),
                        reserved=torch.cuda.memory_reserved(), processes=snapshot_process()))
    stores={}
    for p in target:
        for t in (p,optim.state[p]["exp_avg"],optim.state[p]["exp_avg_sq"]):
            storage=t.untyped_storage()
            stores[storage.data_ptr()]=storage.nbytes()
    peak=torch.cuda.max_memory_allocated()
    eligible=sum(stores.values())
    result=dict(gpu=torch.cuda.get_device_name(),pytorch=str(torch.__version__), seed=174438191, pid=os.getpid(),
                size=args.size, layers=layers, width=width, heads=heads, ffn=ffn, peak_lr=peak_lr,
                vocab=args.vocab, untied=True, params=sum(p.numel() for p in model.parameters()),
                target_params=sum(p.numel() for p in target), eligible_bytes=eligible, peak_allocated_bytes=peak,
                peak_reserved_bytes=torch.cuda.max_memory_reserved(), upper_bound_fraction=eligible/peak,
                fail_even_using_allocated=(eligible*2<=peak), samples=samples)
    (args.output/"gate.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
