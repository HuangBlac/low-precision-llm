"""Replay identical AdamW increments from real FP32-master C4 training on whole rows."""
import argparse
import csv
import json
import math
from pathlib import Path
import torch
import train


class RowReplay:
    def __init__(self, seed):
        self.calls = 0
        self.rng = torch.Generator().manual_seed(seed + 7)
        self.frames = []

    @torch.no_grad()
    def sample(self, params):
        sampled = original_subset(params)
        call = self.calls
        self.calls += 1
        # In the master run: initial fingerprint, then before/after/after for each step.
        if call != 0 and call % 3 != 2:
            return sampled
        depth = len(params)//7
        selected = [w for l in (0, depth//2, depth-1) for w in params[7*l:7*l+7]]
        reference = [w[::w.shape[0]//4][:4].detach().cpu() for w in selected]
        modes = ("nearest", "stochastic", "carry", "shuffled", "bf16")
        if call == 0:
            self.initial = reference
            self.previous = reference
            self.states = {mode: [w.clone() for w in reference] for mode in modes}
            self.correction = {mode:[torch.zeros_like(w) for w in reference]
                               for mode in ("carry","shuffled")}
            return sampled
        increments = [b-a for a,b in zip(self.previous, reference)]
        reference_grid = [train.grid(w) for w in reference]
        total = sum((w-o).double().square().sum().item() for w,o in zip(reference,self.initial))
        for mode in modes:
            error = forward_error = alignment = 0.
            for i,(w, dw, ref) in enumerate(zip(self.states[mode], increments, reference)):
                z = w + dw
                if mode in self.correction:
                    residual = self.correction[mode][i]
                    z = z + (residual.roll(1,-1) if mode=="shuffled" else residual)
                if mode=="bf16":
                    w = z.bfloat16().float()
                else:
                    w = train.grid(z, self.rng if mode=="stochastic" else None)
                if mode in self.correction:
                    residual = z-w
                    scale = residual.abs().amax(-1,keepdim=True).clamp_min(1e-25)/127
                    self.correction[mode][i] = (residual/scale).round().clamp(-127,127).to(torch.int8).float()*scale
                self.states[mode][i] = w
                error += (w-ref).double().square().sum().item()
                forward_error += (train.grid(w)-reference_grid[i]).double().square().sum().item()
                alignment += ((w-self.initial[i]).double()*(ref-self.initial[i]).double()).sum().item()
            self.frames.append(((call+1)//3,mode,math.sqrt(error/total),math.sqrt(forward_error/total),
                                alignment/total))
        self.previous = reference
        return sampled


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("folder",type=Path)
    ap.add_argument("size",choices=("small","medium"))
    ap.add_argument("seed",type=int,choices=train.SEEDS)
    a=ap.parse_args()
    replay=RowReplay(a.seed)
    original_subset=train.subset
    train.subset=replay.sample
    train.run(a.size,a.seed,"master",a.folder)
    dest=a.folder/f"{a.size}-{a.seed}-master"
    assert replay.calls==1+3*train.STEPS
    with (dest/"fixed-updates.csv").open("x") as f:
        out=csv.writer(f)
        out.writerow(("step","mode","relative_weight_error","relative_forward_grid_error","projected_progress"))
        out.writerows(replay.frames)
    (dest/"coverage.json").write_text(json.dumps(dict(rows=sum(w.shape[0] for w in replay.initial),
                                                    coordinates=sum(w.numel() for w in replay.initial)))+"\n")
