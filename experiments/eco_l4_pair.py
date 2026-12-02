"""Paired single-L4 measurement of FP32 master weights and two FP8 writeback policies."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F

import eco_memory_gate as gate


def samples_loss(model, data, start):
    xy = torch.from_numpy(np.array(data[start:start + 513], dtype=np.int64)).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(xy[:-1][None])
        return F.cross_entropy(logits.flatten(0, 1), xy[1:])


@torch.no_grad()
def validate(model, validation):
    original = gate.row_quant
    model.eval()
    scores = {}
    try:
        for mode in ("e4m3", "bf16"):
            if mode == "e4m3":
                gate.row_quant = lambda x, stochastic: original(x, False)
            else:
                gate.row_quant = lambda x, stochastic: x.to(torch.bfloat16)
            losses = [samples_loss(model, validation, i * 512) for i in range(256)]
            scores[mode] = torch.stack(losses).mean().item()
    finally:
        gate.row_quant = original
        model.train()
    return scores


@torch.no_grad()
def initialize_reference(model):
    for module in model.modules():
        if isinstance(module, gate.Projection):
            weight = module.weight
            scale = weight.abs().amax(-1, keepdim=True).clamp_min(1e-20) / 448
            weight.copy_((weight / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale)


def train(args):
    train_data = np.load(args.data / "train.npy", mmap_mode="r")
    validation = np.load(args.data / "validation.npy", mmap_mode="r")
    assert len(train_data) >= args.steps * 4096 + 1 and len(validation) >= 256 * 512 + 1
    device = torch.cuda.get_device_name()
    assert "L4" in device, device
    torch._dynamo.config.recompile_limit = 64
    torch.manual_seed(args.seed)
    layers, width, heads, hidden, peak_lr = gate.CONFIGS["430M"]
    started = time.monotonic()
    model = gate.Model(32128, layers, width, heads, hidden).cuda()
    total_params = sum(p.numel() for p in model.parameters())
    target_params = sum(m.weight.numel() for m in model.modules() if isinstance(m, gate.Projection))
    assert (total_params, target_params) == (549990272, 443023360)
    compact = None
    if args.branch == "A":
        initialize_reference(model)
    else:
        from eco_compact import CompactAdamW
        compact = CompactAdamW(model, feedback=args.branch == "C", seed=args.seed + 1)
    params = list(model.parameters())
    opt = torch.optim.AdamW([
        {"params": [p for p in params if p.ndim == 2], "weight_decay": 0.1},
        {"params": [p for p in params if p.ndim == 1], "weight_decay": 0.0},
    ], betas=(0.9, 0.98), eps=1e-9, fused=True)
    torch.cuda.synchronize()
    # Drop initialization scratch for all branches. Lifetime allocator peaks are kept.
    torch.cuda.empty_cache()
    evaluations, times = [], []
    for step in range(1, args.steps + 1):
        start = time.monotonic()
        opt.zero_grad(set_to_none=True)
        if compact is not None:
            compact.zero_grad()
        train_losses = []
        for micro in range(8):
            loss = samples_loss(model, train_data, ((step - 1) * 8 + micro) * 512)
            (loss / 8).backward()
            train_losses.append(loss.detach())
        gradients = [p.grad for p in params if p.grad is not None]
        if compact is not None:
            gradients.extend(compact.gradients())
        norm = torch.nn.utils.get_total_norm(gradients)
        torch._foreach_mul_(gradients, (1.0 / (norm + 1e-6)).clamp(max=1.0))
        del gradients
        lr = peak_lr * gate.lr_factor(step)
        for group in opt.param_groups:
            group["lr"] = lr
        opt.step()
        if compact is not None:
            compact.step(lr)
        torch.cuda.synchronize()
        times.append(time.monotonic() - start)
        training_nll = torch.stack(train_losses).mean().item()
        print(json.dumps(dict(step=step, train_loss=training_nll, grad_norm=norm.item(),
                              lr=lr, seconds=times[-1])), flush=True)
        if not np.isfinite(training_nll) or not torch.isfinite(norm).item():
            raise FloatingPointError(f"Nonfinite training metrics at step {step}")
        if step % 128 == 0:
            item = dict(step=step, **validate(model, validation))
            if not all(np.isfinite(v) for v in item.values()):
                raise FloatingPointError(f"Nonfinite validation at step {step}")
            evaluations.append(item)
            print(json.dumps(item), flush=True)
    result = dict(branch=args.branch, seed=args.seed, gpu=device, torch=str(torch.__version__),
                  numpy=np.__version__, pid=os.getpid(), total_params=total_params,
                  target_params=target_params, steps=args.steps, tokens=args.steps * 4096,
                  target_weight_and_moment_bytes=(12*target_params if compact is None else compact.target_storage_bytes),
                  evals=evaluations, mean_warm_step_seconds=float(np.mean(times[1:] or times)),
                  wall_seconds=time.monotonic()-started, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(), final_process=gate.snapshot_process())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("branch", choices=["A", "C", "F"])
    parser.add_argument("seed", type=int)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=640, choices=range(1, 641), metavar="1..640")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    query = ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
             "--format=csv,noheader,nounits", "--loop-ms=100"]
    with (args.output / "process.csv").open("w") as f:
        monitor = subprocess.Popen(query, stdout=f)
        try:
            result = train(args)
        finally:
            monitor.terminate()
            monitor.wait()
    samples = []
    for line in (args.output / "process.csv").read_text().splitlines() + result["final_process"].splitlines():
        row = [s.strip() for s in line.split(",")]
        if len(row) == 2 and row[0] == str(result["pid"]) and row[1].isdigit():
            samples.append(int(row[1]))
    if not samples:
        raise RuntimeError("Missing process memory telemetry for this PID")
    result["driver_sample_peak_MiB"] = max(samples)
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
