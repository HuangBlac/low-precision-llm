"""Run the C4 430M pilot on one Mac GPU, serially, with resumable checkpoints."""
import argparse
import contextlib
import fcntl
import json
import math
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

import eco_memory_gate as gate
from eco_compact import CompactAdamW
from eco_l4_pair import initialize_reference

STOP = False
SEED = 174438191
STEPS = 640


def request_stop(signum, frame):
    global STOP
    STOP = True


def emit(path, **record):
    with path.open("a") as f:
        f.write(json.dumps(record, allow_nan=False) + "\n")
    print(json.dumps(record), flush=True)


def loss_on(model, data, offset):
    tokens = torch.from_numpy(np.array(data[offset:offset + 513], dtype=np.int64)).to("mps")
    with torch.autocast("mps", dtype=torch.bfloat16):
        logits = model(tokens[:-1][None])
        return F.cross_entropy(logits.flatten(0, 1).float(), tokens[1:])


@torch.no_grad()
def evaluate(model, data):
    original = gate.row_quant
    model.eval()
    result = {}
    try:
        for mode in ("e4m3", "bf16"):
            if mode == "e4m3":
                gate.row_quant = lambda x, stochastic: original(x, False)
            else:
                gate.row_quant = lambda x, stochastic: x.to(torch.bfloat16)
            scores = [loss_on(model, data, j*512) for j in range(256)]
            result[mode] = torch.stack(scores).mean().item()
    finally:
        model.train()
        gate.row_quant = original
    return result


def save(path, model, optimizer, compact, step, branch, evaluations):
    state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), step=step, branch=branch,
                 seed=SEED, rng=torch.get_rng_state(), metal_rng=torch.mps.get_rng_state(),
                 evaluations=evaluations)
    if compact is not None:
        state["compact"] = dict(counter=compact._step, rng=compact._generator.get_state(),
                                moments=[(g.exp_avg, g.exp_avg_sq) for g in compact._groups])
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def restore(path, model, optimizer, compact, branch):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    assert state["seed"] == SEED and state["branch"] == branch
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    if compact is not None:
        saved = state["compact"]
        for group, (m, v) in zip(compact._groups, saved["moments"], strict=True):
            group.exp_avg, group.exp_avg_sq = m.to("mps"), v.to("mps")
        compact._step = saved["counter"]
        compact._generator.set_state(saved["rng"])
    torch.set_rng_state(state["rng"])
    torch.mps.set_rng_state(state["metal_rng"])
    return state["step"], state["evaluations"]


def train(branch, data, output):
    output.mkdir(exist_ok=True)
    events = output/"events.jsonl"
    ckpt = output/"latest.pt"
    if events.exists() and not ckpt.exists():
        emit(events, event="restart_from_initialization")
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    gate.row_quant = gate.row_quant._torchdynamo_orig_callable
    train_data = np.load(data/"train.npy", mmap_mode="r")
    validation = np.load(data/"validation.npy", mmap_mode="r")
    assert len(train_data) >= 4096*STEPS+1 and len(validation) >= 256*512+1
    layers, width, heads, hidden, peak_lr = gate.CONFIGS["430M"]
    model = gate.Model(32128, layers, width, heads, hidden).to("mps")
    assert sum(p.numel() for p in model.parameters()) == 549990272
    compact = None
    if branch == "A":
        initialize_reference(model)
    else:
        compact = CompactAdamW(model, feedback=branch == "C", seed=SEED+1, compile_update=False)
    params = list(model.parameters())
    optimizer = torch.optim.AdamW([
        {"params":[p for p in params if p.ndim==2], "weight_decay":0.1},
        {"params":[p for p in params if p.ndim==1], "weight_decay":0.0}
    ], fused=True, betas=(0.9,0.98), eps=1e-9)
    step0, evaluations = restore(ckpt, model, optimizer, compact, branch) if ckpt.exists() else (0, [])
    torch.mps.synchronize()
    torch.mps.empty_cache()
    emit(events, event="initialized", branch=branch, seed=SEED, resume_step=step0,
         pid=os.getpid(), macos=platform.mac_ver()[0], torch=str(torch.__version__), device="mps",
         recommended_working_set_bytes=torch.mps.recommended_max_memory())
    for step in range(step0+1, STEPS+1):
        start = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        if compact is not None:
            compact.zero_grad()
        losses = []
        for micro in range(8):
            loss = loss_on(model, train_data, ((step-1)*8+micro)*512)
            (loss/8).backward()
            losses.append(loss.detach())
            if step == 1 and micro == 0:
                torch.mps.synchronize()
                emit(events, event="first_microbatch", seconds=time.monotonic()-start, loss=loss.item())
        grads = [p.grad for p in params if p.grad is not None]
        if compact is not None:
            grads.extend(compact.gradients())
        norm = torch.nn.utils.get_total_norm(grads)
        torch._foreach_mul_(grads, (1/(norm+1e-6)).clamp(max=1.))
        del grads
        lr = peak_lr * gate.lr_factor(step)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.step()
        if compact is not None:
            compact.step(lr)
        torch.mps.synchronize()
        nll, norm_value = torch.stack(losses).mean().item(), norm.item()
        if not math.isfinite(nll) or not math.isfinite(norm_value):
            raise FloatingPointError(f"Nonfinite training value at {step}")
        emit(events, event="update", step=step, tokens=4096*step, loss=nll, norm=norm_value, lr=lr,
             seconds=time.monotonic()-start, metal_live_bytes=torch.mps.current_allocated_memory(),
             metal_driver_bytes=torch.mps.driver_allocated_memory())
        if step % 128 == 0:
            scores = evaluate(model, validation)
            evaluations.append(dict(step=step, **scores))
            emit(events, event="validation", step=step, **scores)
        if step == 4 or step % 128 == 0 or STOP:
            save(ckpt, model, optimizer, compact, step, branch, evaluations)
            emit(events, event="checkpoint", step=step)
        if STOP:
            return 75
    result = dict(branch=branch, seed=SEED, steps=STEPS, evaluations=evaluations)
    (output/"result.json").write_text(json.dumps(result, indent=2)+"\n")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--branch", choices=("A","C","F"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.branch:
        return train(args.branch, args.data, args.out/args.branch)
    with (args.out/"queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (args.out/"queue.pid").write_text(str(os.getpid())+"\n")
        for branch in ("A","C","F"):
            if (args.out/branch/"result.json").exists():
                continue
            proc = subprocess.run([sys.executable,"-u",__file__,str(args.data),str(args.out),"--branch",branch])
            if proc.returncode:
                return proc.returncode
        return 0


if __name__ == "__main__":
    sys.exit(main())
