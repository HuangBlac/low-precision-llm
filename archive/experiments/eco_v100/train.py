"""Matched 430M A/C/F experiment with E4M3 storage and FP16 compute on Volta."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time

import numpy as np
import torch
from torch.nn import functional as F

import volta_model as network
from volta_compact import CompactAdamW, _encode_rows, _decode_rows
from eco_diagnostics import lr_factor

SEED = 135725581
STEPS = 640
PEAK_LR = 0.00015
MEMBERS = ("C", "F", "A")
DATA = {"train.npy": "f1d38eb88541b02506f9e8de0a5721eacc655a12964bad890b9bcce1b91a4aa7",
        "validation.npy": "d5333e3197da16b196f3b540677af3e45d329c922ae02d65abbe6253ec8b311b"}
STOP = False


def stop_after_update(*_):
    global STOP
    STOP = True


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")
    os.replace(tmp, path)


def emit(path, **record):
    text = json.dumps(dict(time=time.time(), **record), allow_nan=False)
    with path.open("a") as f:
        print(text, file=f)
    print(text, flush=True)


def setup(branch, device, *, tiny=False):
    torch.manual_seed(SEED)
    args = (128, 1, 128, 1, 128) if tiny else (32128, 13, 1664, 13, 4608)
    model = network.Model(*args).to(device)
    if not tiny and sum(p.numel() for p in model.parameters()) != 549990272:
        raise ValueError("Incorrect 430M model configuration")
    compact = None
    if branch == "A":
        with torch.no_grad():
            for layer in model.modules():
                if isinstance(layer, network.Projection):
                    w = layer.weight
                    scale = w.abs().amax(-1, keepdim=True).clamp_min(1e-20) / 448
                    w.copy_(_decode_rows(_encode_rows(w, scale), scale))
    else:
        compact = CompactAdamW(model, feedback=branch == "C", seed=SEED + 1)
    params = list(model.parameters())
    optimizer = torch.optim.AdamW([
        {"params": [p for p in params if p.ndim == 2], "weight_decay": 0.1},
        {"params": [p for p in params if p.ndim == 1], "weight_decay": 0.0},
    ], betas=(0.9, 0.98), eps=1e-9, fused=device.type == "cuda")
    return model, optimizer, compact


def loss_on(model, data, offset, device, *, length=512):
    tokens = torch.from_numpy(np.array(data[offset:offset+length+1], dtype=np.int64)).to(device)
    with torch.autocast(device.type, dtype=torch.float16):
        logits = model(tokens[:-1][None])
    return F.cross_entropy(logits.flatten(0, 1).float(), tokens[1:])


def rng_state(device):
    return (torch.get_rng_state(), torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def reset_rng(device, rng):
    torch.set_rng_state(rng[0])
    if device.type == "cuda":
        torch.cuda.set_rng_state(rng[1], device)


def update(model, opt, compact, data, device, step, loss_scale, *, length=512, microbatches=8):
    # A failed scaled attempt replays the same samples and random forward rounding.
    before = rng_state(device)
    for attempt in range(12):
        opt.zero_grad(set_to_none=True)
        if compact is not None:
            compact.zero_grad()
        losses = []
        for micro in range(microbatches):
            offset = ((step-1)*microbatches + micro)*length
            loss = loss_on(model, data, offset, device, length=length)
            (loss * (loss_scale / microbatches)).backward()
            losses.append(loss.detach())
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if compact is not None:
            grads.extend(compact.gradients())
        torch._foreach_mul_(grads, 1.0 / loss_scale)
        norm = torch.stack(torch._foreach_norm(grads)).norm()
        nll, norm_v = torch.stack((torch.stack(losses).mean(), norm)).tolist()
        if not math.isfinite(nll):
            raise FloatingPointError(f"nonfinite unscaled loss at step {step}")
        if math.isfinite(norm_v):
            break
        loss_scale /= 2
        reset_rng(device, before)
    else:
        raise FloatingPointError(f"nonfinite gradients after loss-scale retries at step {step}")
    torch._foreach_mul_(grads, min(1., 1 / (norm_v + 1e-6)))
    lr = PEAK_LR * lr_factor(step)
    for group in opt.param_groups:
        group["lr"] = lr
    opt.step()
    if compact is not None:
        compact.step(lr)
    return nll, norm_v, loss_scale, attempt


@torch.no_grad()
def evaluate(model, data, device, *, windows=256, length=512):
    model.eval()
    original = network.row_quant
    scores = {}
    try:
        for key in ("e4m3", "fp16"):
            network.row_quant = ((lambda x, stochastic: original(x, False)) if key == "e4m3"
                                 else (lambda x, stochastic: x.to(torch.float16)))
            losses = [loss_on(model, data, i*length, device, length=length) for i in range(windows)]
            scores[key] = torch.stack(losses).mean().item()
            if not math.isfinite(scores[key]):
                raise FloatingPointError(f"nonfinite {key} validation")
    finally:
        network.row_quant = original
        model.train()
    return scores


def save(path, model, optimizer, compact, device, step, branch, evals, scale, signature):
    state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), step=step,
                 branch=branch, seed=SEED, signature=signature, rng=rng_state(device),
                 evals=evals, loss_scale=scale)
    if compact is not None:
        state["compact"] = dict(step=compact._step, rng=compact._generator.get_state(),
                                moments=[(g.exp_avg, g.exp_avg_sq) for g in compact._groups])
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def restore(path, model, opt, compact, device, branch, signature):
    state = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
    if (state["branch"], state["seed"], state["signature"]) != (branch, SEED, signature):
        raise ValueError("checkpoint provenance mismatch")
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    if compact is not None:
        c = state["compact"]
        for group, (m, v) in zip(compact._groups, c["moments"], strict=True):
            group.exp_avg, group.exp_avg_sq = m.to(device), v.to(device)
        compact._step = c["step"]
        compact._generator.set_state(c["rng"])
    reset_rng(device, state["rng"])
    return state["step"], state["evals"], state["loss_scale"]


def branch_run(branch, root, train_data, valid, device, signature, stop_at):
    out = root/branch
    out.mkdir(exist_ok=True)
    result, ckpt, events = out/"result.json", out/"latest.pt", out/"events.jsonl"
    if result.exists():
        old = json.loads(result.read_text())
        if (old["signature"], old["branch"], old["seed"], old["steps"]) != (signature, branch, SEED, STEPS):
            raise ValueError("output already belongs to another run")
        return True
    model, opt, compact = setup(branch, device)
    step, evals, scale = restore(ckpt, model, opt, compact, device, branch, signature) if ckpt.exists() else (0, [], 128.)
    torch.cuda.reset_peak_memory_stats()
    emit(events, event="start", branch=branch, seed=SEED, resume_step=step, **signature)
    while step < STEPS:
        if STOP or time.time() >= stop_at:
            if step:
                save(ckpt, model, opt, compact, device, step, branch, evals, scale, signature)
                emit(events, event="checkpoint", step=step)
            return False
        step += 1
        t = time.monotonic()
        loss, norm, scale, retries = update(model, opt, compact, train_data, device, step, scale)
        torch.cuda.synchronize()
        emit(events, event="update", step=step, loss=loss, norm=norm, seconds=time.monotonic()-t,
             loss_scale=scale, overflow_retries=retries, tokens=step*4096)
        if step % 128 == 0:
            t = time.monotonic()
            item = dict(step=step, **evaluate(model, valid, device))
            evals.append(item)
            emit(events, event="validation", seconds=time.monotonic()-t, **item)
        due = STOP or time.time() >= stop_at
        if step % 64 == 0 or due or step == 4:
            save(ckpt, model, opt, compact, device, step, branch, evals, scale, signature)
            emit(events, event="checkpoint", step=step)
        if due and step != STEPS:
            return False
    atomic_json(result, dict(signature=signature, seed=SEED, branch=branch, steps=step,
                             evals=evals, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                             peak_reserved_bytes=torch.cuda.max_memory_reserved()))
    return True


def summarize(root, signature):
    rows = {}
    for branch in MEMBERS:
        result = json.loads((root/branch/"result.json").read_text())
        if result["signature"] != signature or result["seed"] != SEED or result["steps"] != 640:
            raise ValueError("incomplete or mismatched trajectories")
        late = [r["e4m3"] for r in result["evals"] if r["step"] in (384,512,640)]
        if [r["step"] for r in result["evals"]] != [128,256,384,512,640]:
            raise ValueError("unexpected validation schedule")
        rows[branch] = sum(late)/len(late)
    direct, feedback = rows["F"]-rows["A"], rows["C"]-rows["A"]
    atomic_json(root/"paired.json", dict(seed=SEED, signature=signature, late_e4m3_nll=rows,
                direct_minus_reference=direct, feedback_minus_reference=feedback,
                direct_degrades_and_feedback_recovers=direct >= .02 and abs(feedback) <= .01))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stop-at", required=True, type=float, help="Unix time to checkpoint and stop before lease expiry")
    args = parser.parse_args()
    gpu = torch.cuda.get_device_name()
    if "V100" not in gpu or torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError(f"expected V100 (SM70), got {gpu}")
    inputs = {}
    for name, expected in DATA.items():
        p = args.data/name
        if hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            raise ValueError(f"input digest mismatch for {name}")
        inputs[name] = np.load(p, mmap_mode="r")
    signature = dict(gpu=gpu, torch=str(torch.__version__), cuda=str(torch.version.cuda),
                     operands="software E4M3 to FP16", protocol_sha256=hashlib.sha256(
                         b"".join(Path(__file__).with_name(p).read_bytes() for p in
                                  ("train.py", "volta_model.py", "volta_compact.py", "eco_diagnostics.py"))
                     ).hexdigest())
    args.output.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, stop_after_update)
    signal.signal(signal.SIGINT, stop_after_update)
    with (args.output/"queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for branch in MEMBERS:
            if STOP or time.time() >= args.stop_at:
                return 75
            if not branch_run(branch, args.output, inputs["train.npy"], inputs["validation.npy"],
                              torch.device("cuda"), signature, args.stop_at):
                return 75
            torch.cuda.empty_cache()
        summarize(args.output, signature)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
