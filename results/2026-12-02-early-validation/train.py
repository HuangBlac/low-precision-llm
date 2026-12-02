"""Paired C4 training with an intervention only at projection weight writeback."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/eco_v100"))
import volta_model as network

SHAPES = {"small": (12, 768, 6, 2048), "medium": (16, 1024, 8, 2816),
          "large": (28, 2048, 16, 5504)}
SEEDS = (174438191, 135725581, 192268709)
MODES = ("master", "nearest", "stochastic", "carry", "shuffled", "bf16", "eco")
WINDOW = 256
STEPS = 32
LR = 0.0002
VALID_STARTS = np.linspace(0, 510, 24, dtype=int) * WINDOW


def grid(w, rng=None):
    scale = w.abs().amax(-1, keepdim=True).clamp_min(1e-20) / 448
    x = (w / scale).clamp(-448, 448)
    if rng is not None:
        mag = x.abs()
        spacing = torch.exp2(mag.clamp_min(2**-6).log2().floor() - 3)
        position = mag / spacing
        lower = position.floor()
        draw = torch.rand(x.shape, device=x.device, generator=rng)
        x = (lower + (draw < position - lower)) * spacing * x.sign()
    return x.to(torch.float8_e4m3fn).float() * scale


class ForwardRound(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w):
        return grid(w).half()

    @staticmethod
    def backward(ctx, gradient):
        return gradient.float()


class Projection(network.Projection):
    def forward(self, x):
        return F.linear(x, ForwardRound.apply(self.weight))


def windows(token_ids, starts, device):
    sequences = np.stack([token_ids[i:i+WINDOW+1] for i in starts]).astype(np.int64)
    batch = torch.from_numpy(sequences).to(device)
    return batch[:, :-1], batch[:, 1:]


def nll(model, x, y):
    with torch.autocast(device_type=x.device.type, dtype=torch.float16):
        logits = model(x)
    return F.cross_entropy(logits.float().flatten(0, 1), y.reshape(-1), reduction="none")


@torch.no_grad()
def evaluate(model, validation, device):
    losses = []
    for starts in VALID_STARTS.reshape(-1, 4):
        x, y = windows(validation, starts, device)
        losses.extend(nll(model, x, y).view(-1, WINDOW).mean(1).tolist())
    return np.array(losses)


@torch.no_grad()
def writeback(projections, mode, carries, rng, optimizer, step):
    for i, w in enumerate(projections):
        if mode == "bf16":
            w.copy_(w.bfloat16())
            continue
        z = w
        if i in carries:
            codes, scale = carries[i]
            if mode == "shuffled":
                codes = codes.roll(1, dims=-1)
            z = z + codes.float() * scale
        decoded = grid(z, rng if mode in ("stochastic", "eco") else None)
        if mode == "eco":
            state = optimizer.state[w]
            denominator = (state["exp_avg_sq"] / (1-0.98**step)).sqrt() + 1e-8
            correction = (1-0.9**step) / LR * (1-1/0.9)
            state["exp_avg"].addcmul_(denominator, z-decoded, value=correction)
        if mode in ("carry", "shuffled"):
            residual = z - decoded
            scale = residual.abs().amax(-1, keepdim=True).clamp_min(1e-25) / 127
            carries[i] = ((residual / scale).round().clamp(-127, 127).to(torch.int8), scale)
        w.copy_(decoded)


def subset(projections):
    # The same 4 x 32 coordinates in each of seven projections at three depths.
    selected = [p for block in (0, len(projections)//14, len(projections)//7-1)
                for p in projections[block*7:(block+1)*7]]
    return torch.cat([p[::max(1, p.shape[0]//4), ::max(1, p.shape[1]//32)][:4,:32].flatten()
                      for p in selected]).detach().float()


def run(size, seed, mode, out):
    dest = out / f"{size}-{seed}-{mode}"
    if (dest / "summary.json").exists():
        return
    dest.mkdir(parents=True, exist_ok=False)
    device = torch.device("mps")
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    rng = torch.Generator(device=device).manual_seed(seed + 1)
    data_dir = ROOT / "results/2026-12-01-eco-l4-gate"
    train = np.load(data_dir / "train.npy", mmap_mode="r")
    valid = np.load(data_dir / "validation.npy", mmap_mode="r")
    # Position-independent random stream, identical across writeback arms and sizes.
    starts = np.random.default_rng(seed).choice((len(train)-1)//WINDOW, STEPS*2, replace=False)
    starts = starts.reshape(STEPS,2)*WINDOW
    network.Projection = Projection
    model = network.Model(32128, *SHAPES[size]).to(device)
    params = [layer.weight for layer in model.modules() if isinstance(layer, Projection)]
    with torch.no_grad():
        for w in params:
            w.copy_(grid(w))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9,0.98),
                                  eps=1e-8, weight_decay=0, foreach=False)
    carries = {}
    fingerprint = hashlib.sha256(subset(params).cpu().numpy().tobytes()).hexdigest()
    scores = {0: evaluate(model, valid, device)}
    start_time = time.monotonic()
    with (dest / "steps.csv").open("w", buffering=1) as stream:
        writer = csv.writer(stream)
        writer.writerow(("step","train_nll","gradient_norm","desired_update_l2","actual_update_l2",
                         "unchanged_sample_fraction","projection_coefficient"))
        for step, offsets in enumerate(starts,1):
            optimizer.zero_grad(set_to_none=True)
            x, y = windows(train, offsets, device)
            loss = nll(model,x,y).mean()
            (loss*256).backward()
            for p in model.parameters():
                p.grad.div_(256)
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
            before = subset(params)
            optimizer.step()
            proposal = subset(params) - before
            if mode != "master":
                writeback(params, mode, carries, rng, optimizer, step)
            actual = subset(params) - before
            denom = proposal.square().sum()
            stats = torch.stack((loss.detach(), grad_norm, denom.sqrt(), actual.norm(),
                                 actual.eq(0).float().mean(), (proposal*actual).sum()/denom)).tolist()
            if not all(map(math.isfinite, stats)):
                raise FloatingPointError(stats)
            writer.writerow((step, *stats))
            if step in (16,32):
                scores[step] = evaluate(model,valid,device)
    result = dict(size=size,seed=seed,mode=mode,steps=STEPS,sequence=WINDOW,batch=2,lr=LR,
                  parameters=sum(p.numel() for p in model.parameters()),
                  projection_parameters=sum(p.numel() for p in params),
                  projection_rows=sum(p.shape[0] for p in params), initial_sample_sha256=fingerprint,
                  sample_order_sha256=hashlib.sha256(starts.astype("<i8").tobytes()).hexdigest(),
                  seconds=time.monotonic()-start_time, device=str(device),torch=str(torch.__version__),
                  val={k:float(v.mean()) for k,v in scores.items()})
    np.savez(dest / "validation.npz", starts=VALID_STARTS, **{f"step{k}":v for k,v in scores.items()})
    (dest / "summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("output", type=Path)
    ap.add_argument("size", choices=("small","medium"))
    ap.add_argument("seed", type=int, choices=SEEDS)
    ap.add_argument("mode", choices=MODES)
    args=ap.parse_args()
    run(args.size,args.seed,args.mode,args.output)
