"""Continue the matched 430M protocol with B, D or E on the same V100 configuration."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import time

import numpy as np
import torch

import train as pilot
from eco_followup.volta_model_step import FollowupAdamW

HERE = Path(__file__).resolve().parent


def setup(device, branch, *, tiny=False):
    torch.manual_seed(pilot.SEED)
    dims = (128, 1, 128, 1, 128) if tiny else (32128, 13, 1664, 13, 4608)
    model = pilot.network.Model(*dims).to(device)
    targeted = FollowupAdamW(model, branch, pilot.SEED)
    params = list(model.parameters())
    other = torch.optim.AdamW(
        [
            {"params": [p for p in params if p.ndim == 2], "weight_decay": 0.1},
            {"params": [p for p in params if p.ndim == 1], "weight_decay": 0.0},
        ],
        betas=(0.9, 0.98),
        eps=1e-9,
        fused=device.type == "cuda",
    )
    return model, other, targeted


def checkpoint(path, model, opt, target, device, step, scale, evals, identity):
    temp = path.with_suffix(".tmp")
    torch.save(
        dict(
            identity=identity,
            step=step,
            scale=scale,
            evals=evals,
            model=model.state_dict(),
            other=opt.state_dict(),
            target=target.state_dict(),
            rng=pilot.rng_state(device),
        ),
        temp,
    )
    os.replace(temp, path)


def restore(path, model, opt, target, device, identity):
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if saved["identity"] != identity:
        raise ValueError(
            "Resume requires the same branch, seed, code and device configuration"
        )
    model.load_state_dict(saved["model"])
    opt.load_state_dict(saved["other"])
    target.load_state_dict(saved["target"])
    pilot.reset_rng(device, saved["rng"])
    return saved["step"], saved["scale"], saved["evals"]


def run(args):
    device = torch.device("cuda")
    pilot_result = json.loads((args.pilot / "paired.json").read_text())
    sig = pilot_result["signature"]
    if (
        pilot_result["seed"] != pilot.SEED
        or sig["gpu"] != torch.cuda.get_device_name()
        or torch.cuda.get_device_capability() != (7, 0)
        or sig["torch"] != str(torch.__version__)
        or sig["cuda"] != str(torch.version.cuda)
    ):
        raise ValueError(
            "Supply the completed A/C/F V100 comparison from the same configuration"
        )
    source_sha = hashlib.sha256(
        b"".join(
            p.read_bytes()
            for p in [
                Path(pilot.__file__),
                Path(pilot.network.__file__),
                Path(pilot.__file__).with_name("volta_compact.py"),
                Path(pilot.lr_factor.__code__.co_filename),
            ]
        )
    ).hexdigest()
    if source_sha != sig["protocol_sha256"]:
        raise ValueError("The pilot training sources differ from the reference result")
    if not pilot_result["direct_degrades_and_feedback_recovers"]:
        raise ValueError(
            "The pilot did not meet the prespecified loss criteria for follow-up"
        )
    from eco_followup import projected_adamw, volta_model_step
    from eco_compact import _encode_rows

    sources = [
        __file__,
        projected_adamw.__file__,
        volta_model_step.__file__,
        _encode_rows.__code__.co_filename,
    ]
    identity = dict(
        pilot=sig,
        branch=args.branch,
        seed=pilot.SEED,
        followup_sha256=hashlib.sha256(
            b"".join(Path(p).read_bytes() for p in sources)
        ).hexdigest(),
    )
    data = {}
    for k, sha in pilot.DATA.items():
        p = args.data / k
        if hashlib.sha256(p.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Unexpected data file: {k}")
        data[k] = np.load(p, mmap_mode="r")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        model, opt, target = setup(device, args.branch)
        ckpt = args.out / "latest.pt"
        result = args.out / "result.json"
        if result.exists():
            if json.loads(result.read_text())["identity"] != identity:
                raise ValueError("Existing result belongs to another run")
            return 0
        step, scale, evals = (
            restore(ckpt, model, opt, target, device, identity)
            if ckpt.exists()
            else (0, 128.0, [])
        )
        signal.signal(signal.SIGTERM, pilot.stop_after_update)
        signal.signal(signal.SIGINT, pilot.stop_after_update)
        events = args.out / "events.jsonl"
        pilot.emit(events, event="start", step=step, identity=identity)
        while step < pilot.STEPS:
            if pilot.STOP or time.time() >= args.stop_at:
                if step:
                    checkpoint(
                        ckpt, model, opt, target, device, step, scale, evals, identity
                    )
                return 75
            step += 1
            loss, norm, scale, retries = pilot.update(
                model, opt, target, data["train.npy"], device, step, scale
            )
            pilot.emit(
                events,
                event="update",
                step=step,
                loss=loss,
                norm=norm,
                loss_scale=scale,
                retries=retries,
            )
            if target.last_diagnostics:
                torch.save(target.last_diagnostics, args.out / f"blocks-{step:03}.pt")
            if step % 128 == 0:
                scores = pilot.evaluate(model, data["validation.npy"], device)
                evals.append(dict(step=step, **scores))
                pilot.emit(events, event="validation", **evals[-1])
            if step == 4 or step % 64 == 0:
                checkpoint(
                    ckpt, model, opt, target, device, step, scale, evals, identity
                )
                if args.branch == "D" and step == 512:
                    fork = args.out / "step-512.pt"
                    if not fork.exists():
                        os.link(ckpt, fork)
        pilot.atomic_json(result, dict(identity=identity, steps=step, evals=evals))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("branch", choices=["B", "D", "E"])
    parser.add_argument("data", type=Path)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stop-at", type=float, required=True)
    raise SystemExit(run(parser.parse_args()))
