"""Run the unchanged A numerical protocol with fewer disk writes in a bounded lease."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import signal
import time

import numpy as np
import torch
import train as pilot
from reference_cache import ReferenceGrid

SAVES = (128, 384, 512, 640)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--stop-at", type=float, required=True)
    args = parser.parse_args()
    root = args.root
    branch = "A"
    device = torch.device("cuda")
    with (root / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ref = json.loads((root / "C/result.json").read_text())
        direct = json.loads((root / "F/result.json").read_text())
        sig = ref["signature"]
        digest = hashlib.sha256(
            b"".join(
                Path(pilot.__file__).with_name(name).read_bytes()
                for name in (
                    "train.py",
                    "volta_model.py",
                    "volta_compact.py",
                    "eco_diagnostics.py",
                )
            )
        ).hexdigest()
        if not (
            sig == direct["signature"]
            and sig["protocol_sha256"] == digest
            and ref["seed"] == direct["seed"] == pilot.SEED
            and ref["steps"] == direct["steps"] == 640
            and sig["gpu"] == torch.cuda.get_device_name()
            and sig["cuda"] == str(torch.version.cuda)
            and sig["torch"] == str(torch.__version__)
        ):
            raise ValueError("Reference run does not match C and F")
        inputs = {}
        for name, expected in pilot.DATA.items():
            p = args.data / name
            if hashlib.sha256(p.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Data digest mismatch: {name}")
            inputs[name] = np.load(p, mmap_mode="r")
        out = root / branch
        out.mkdir(exist_ok=True)
        ckpt, events = out / "latest.pt", out / "events.jsonl"
        if (out / "result.json").exists():
            pilot.summarize(root, sig)
            return 0
        model, opt, compact = pilot.setup(branch, device)
        step, evals, scale = (
            pilot.restore(ckpt, model, opt, compact, device, branch, sig)
            if ckpt.exists()
            else (0, [], 128.0)
        )
        signal.signal(signal.SIGTERM, pilot.stop_after_update)
        signal.signal(signal.SIGINT, pilot.stop_after_update)
        policy = dict(
            regular_checkpoint_steps=list(SAVES),
            controller_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        )
        # Only enable the cache after the same-device byte-for-byte tests passed.
        proof = json.loads((root / "reference-cache-check.json").read_text())
        if (
            not proof["equal_rng"]
            or proof["equal_updates"] != 3
            or proof["device"] != "cuda"
        ):
            raise ValueError("Missing CUDA reference-cache equivalence proof")
        grid = ReferenceGrid()
        pilot.network.row_quant = grid
        policy["reference_grid_cache"] = (
            "Refresh endpoints at each optimizer update; fresh randomness per forward"
        )
        policy["cache_sha256"] = hashlib.sha256(
            Path(__file__).with_name("reference_cache.py").read_bytes()
        ).hexdigest()
        pilot.atomic_json(out / "checkpoint-policy.json", policy)
        pilot.emit(
            events,
            event="start",
            branch=branch,
            seed=pilot.SEED,
            resume_step=step,
            **sig,
        )
        torch.cuda.reset_peak_memory_stats()
        while step < pilot.STEPS:
            if pilot.STOP or time.time() >= args.stop_at:
                if step:
                    pilot.save(
                        ckpt,
                        model,
                        opt,
                        compact,
                        device,
                        step,
                        branch,
                        evals,
                        scale,
                        sig,
                    )
                    pilot.emit(events, event="checkpoint", step=step)
                return 75
            step += 1
            grid.clear()
            start = time.monotonic()
            loss, norm, scale, retries = pilot.update(
                model, opt, compact, inputs["train.npy"], device, step, scale
            )
            torch.cuda.synchronize()
            pilot.emit(
                events,
                event="update",
                step=step,
                loss=loss,
                norm=norm,
                seconds=time.monotonic() - start,
                loss_scale=scale,
                overflow_retries=retries,
                tokens=step * 4096,
            )
            if step % 128 == 0:
                start = time.monotonic()
                scores = dict(
                    step=step, **pilot.evaluate(model, inputs["validation.npy"], device)
                )
                evals.append(scores)
                pilot.emit(
                    events,
                    event="validation",
                    seconds=time.monotonic() - start,
                    **scores,
                )
            if step in SAVES:
                pilot.save(
                    ckpt, model, opt, compact, device, step, branch, evals, scale, sig
                )
                pilot.emit(events, event="checkpoint", step=step)
        pilot.atomic_json(
            out / "result.json",
            dict(
                signature=sig,
                seed=pilot.SEED,
                branch=branch,
                steps=step,
                evals=evals,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                checkpoint_policy=policy,
            ),
        )
        pilot.summarize(root, sig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
