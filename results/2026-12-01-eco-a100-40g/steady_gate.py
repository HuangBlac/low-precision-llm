"""Check an unresolved short gate across uninterrupted accumulation and evaluation."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
import eco_memory_gate as gate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("size", choices=gate.CONFIGS)
    parser.add_argument("backend", choices=("native", "emulated"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.backend == "emulated":
        from ampere_quant import row_quant
        gate.row_quant = row_quant

    layers, width, heads, hidden, lr = gate.CONFIGS[args.size]
    train = np.load("train.npy", mmap_mode="r")
    validation = np.load("validation.npy", mmap_mode="r")
    torch.manual_seed(174438191)
    model = gate.Model(32128, layers, width, heads, hidden).cuda()
    target = [module.weight for module in model.modules() if isinstance(module, gate.Projection)]
    with torch.no_grad():
        for p in target:
            scale = p.abs().amax(-1, keepdim=True).clamp_min(1e-20) / 448
            p.copy_((p/scale).clamp(-448, 448).to(torch.float8_e4m3fn).float()*scale)
    opt = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.ndim == 2], "weight_decay": 0.1},
        {"params": [p for p in model.parameters() if p.ndim == 1], "weight_decay": 0.0},
    ], betas=(0.9, 0.98), eps=1e-9, fused=True)

    def loss_for(data, offset):
        xy = torch.from_numpy(np.array(data[offset:offset+513], dtype=np.int64)).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xy[:-1][None])
            return F.cross_entropy(logits.flatten(0, 1), xy[1:])

    times, train_losses = [], []
    for step in range(1, 22):
        torch.cuda.synchronize()
        start = time.monotonic()
        opt.zero_grad(set_to_none=True)
        batch_losses = []
        for micro in range(8):
            loss = loss_for(train, ((step-1)*8+micro)*512)
            (loss / 8).backward()
            batch_losses.append(loss.detach())
        for group in opt.param_groups:
            group["lr"] = lr * gate.lr_factor(step)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        torch.cuda.synchronize()
        times.append(time.monotonic()-start)
        train_losses.append(torch.stack(batch_losses).mean().item())
        assert torch.isfinite(norm)
        print(json.dumps({"step": step, "s": times[-1], "train_loss": train_losses[-1]}), flush=True)

    # Evaluation requests deterministic rounding for both weight and activation operands.
    original = gate.row_quant
    gate.row_quant = lambda tensor, stochastic: original(tensor, False)
    with torch.no_grad():
        model.eval()
        heldout = torch.stack([loss_for(validation, i*512) for i in range(256)]).mean().item()
    stores = {}
    for p in target:
        for tensor in [p,opt.state[p]["exp_avg"],opt.state[p]["exp_avg_sq"]]:
            storage=tensor.untyped_storage()
            stores[storage.data_ptr()]=storage.nbytes()
    import os
    record = dict(size=args.size, backend=args.backend, pid=os.getpid(), full_updates=21,
                  val_sequences=256, val_loss=heldout, eligible_bytes=sum(stores.values()),
                  warm_mean_sec=sum(times[1:])/20, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(), final_process=gate.snapshot_process())
    args.output.write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps(record),flush=True)


if __name__=="__main__":
    main()
