"""Replay one F update and measure random writeback on fixed projection coordinates."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import train as pilot
import volta_compact as compact_module


def evenly_spaced(n, count):
    return [j * n // min(n, count) for j in range(min(n, count))]


def sample_map(model):
    by_storage = {}
    layers = {0, len(model.blocks) // 2, len(model.blocks) - 1}
    for name, m in model.named_modules():
        if (
            not isinstance(m, compact_module.CompactProjection)
            or int(name.split(".")[1]) not in layers
        ):
            continue
        width = m.codes.size(1)
        first = m.codes.storage_offset() // width
        entries = by_storage.setdefault(m.codes.untyped_storage().data_ptr(), [])
        for row in evenly_spaced(m.codes.size(0), 4):
            entries.append((first + row, name, row))
    return by_storage


def prepare_samples(
    codes, scale, grad, m, v, draws, hp, beta1, beta2, eps, decay, selections
):
    width = codes.size(1)
    first = codes.storage_offset() // width
    chosen = [
        (row - first, name, localrow)
        for row, name, localrow in selections
        if first <= row < first + codes.size(0)
    ]
    if not chosen:
        return None
    ix = torch.tensor([r[0] for r in chosen], device=codes.device)
    old = codes[ix]
    oldscale = scale[ix]
    w = compact_module._decode_rows(old, oldscale)
    lr, b1, b2 = hp.unbind()
    moment = m[ix].lerp(grad[ix], 1 - beta1)
    variance = v[ix] * beta2 + grad[ix].square() * (1 - beta2)
    proposed = w * (1 - lr * decay) - (lr / b1) * (
        moment / ((variance / b2).sqrt() + eps)
    )
    amax = proposed.abs().amax(-1, keepdim=True)
    newscale = torch.where(amax > 0, amax / 448, 1.0)
    expected = compact_module._encode_rows(proposed, newscale, draws[ix])
    return chosen, ix, old, oldscale, w, proposed, newscale, expected


def read_samples(prepared, codes, scales):
    chosen, ix, old, oldscale, w, proposed, newscale, expected = prepared
    actual = codes[ix]
    if not torch.equal(expected, actual) or not torch.equal(scales[ix], newscale):
        raise RuntimeError("Sample readback disagrees with actual F writeback")
    selected = evenly_spaced(codes.size(1), 32)
    oldlevel = (
        old[:, selected].contiguous().view(torch.float8_e4m3fn).float().cpu().numpy()
    )
    newlevel = (
        actual[:, selected].contiguous().view(torch.float8_e4m3fn).float().cpu().numpy()
    )
    oldscale = oldscale.flatten().cpu().numpy()
    newscale = newscale.flatten().cpu().numpy()
    before = w[:, selected].cpu().numpy()
    target = proposed[:, selected].cpu().numpy()
    levels = (
        torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).float().numpy()
    )
    levels = np.concatenate((-levels[1:][::-1], levels))
    rows = []
    for i, (_, name, row) in enumerate(chosen):
        for j, col in enumerate(selected):
            old_s, new_s = float(oldscale[i]), float(newscale[i])
            old_l, new_l = float(oldlevel[i, j]), float(newlevel[i, j])
            pre, post = float(before[i, j]), float(target[i, j])
            delta = post - pre
            idx = int(np.searchsorted(levels, old_l))
            neighbour = idx + int(np.sign(delta))
            h = (
                abs(float(levels[neighbour]) - old_l) * old_s
                if delta and 0 <= neighbour < len(levels)
                else 0.0
            )
            normalized = float(np.float32(post) / np.float32(new_s))
            loc = int(np.searchsorted(levels, normalized))
            if 0 < loc < len(levels) and float(levels[loc]) != normalized:
                low, high = map(float, levels[loc - 1 : loc + 1])
                p_up = (normalized - low) / (high - low)
                picked_upper = int(new_l == high)
            else:
                low = high = p_up = picked_upper = None
            decoded = float(np.float32(new_l) * np.float32(new_s))
            rows.append(
                dict(
                    projection=name,
                    row=row,
                    column=col,
                    old_scale=old_s,
                    new_scale=new_s,
                    scale_changed=old_s != new_s,
                    old_grid_value=old_l,
                    new_grid_value=new_l,
                    proposed_change=delta,
                    old_directional_spacing=h,
                    change_in_old_grid_units=abs(delta) / h if h else None,
                    actual_change=decoded - pre,
                    residual=post - decoded,
                    lower_new_level=low,
                    upper_new_level=high,
                    p_upper=p_up,
                    picked_upper=picked_upper,
                    at_new_endpoint=abs(new_l) == 448,
                    zero_proposed_change=delta == 0,
                )
            )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("records", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--at", required=True, type=int)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    data_path = args.data / "train.npy"
    if hashlib.sha256(data_path.read_bytes()).hexdigest() != pilot.DATA["train.npy"]:
        raise ValueError("Training data mismatch")
    events = [json.loads(l) for l in (args.records / "F/events.jsonl").open()]
    sig = next(
        {k: r[k] for k in ("gpu", "torch", "cuda", "operands", "protocol_sha256")}
        for r in events
        if r["event"] == "start"
    )
    digest = hashlib.sha256(
        b"".join(
            Path(pilot.__file__).with_name(n).read_bytes()
            for n in (
                "train.py",
                "volta_model.py",
                "volta_compact.py",
                "eco_diagnostics.py",
            )
        )
    ).hexdigest()
    if (digest, torch.cuda.get_device_name(), str(torch.__version__)) != (
        sig["protocol_sha256"],
        sig["gpu"],
        sig["torch"],
    ):
        raise ValueError("Replay protocol or hardware mismatch")
    expected = next(
        r for r in events if r["event"] == "update" and r["step"] == args.at + 1
    )
    device = torch.device("cuda")
    model, opt, compact = pilot.setup("F", device)
    step, _, loss_scale = pilot.restore(
        args.checkpoint, model, opt, compact, device, "F", sig
    )
    if step != args.at:
        raise ValueError(f"Checkpoint is step {step}")
    lookup = sample_map(model)
    items = []
    orig = compact_module._adamw_update

    def traced(codes, scale, grad, m, v, u, hp, b1, b2, eps, decay, feedback):
        chosen = lookup.get(codes.untyped_storage().data_ptr(), [])
        prepared = prepare_samples(
            codes, scale, grad, m, v, u, hp, b1, b2, eps, decay, chosen
        )
        orig(codes, scale, grad, m, v, u, hp, b1, b2, eps, decay, feedback)
        if prepared is not None:
            items.extend(read_samples(prepared, codes, scale))

    compact_module._adamw_update = traced
    try:
        loss, norm, _, _ = pilot.update(
            model,
            opt,
            compact,
            np.load(data_path, mmap_mode="r"),
            device,
            step + 1,
            loss_scale,
        )
    finally:
        compact_module._adamw_update = orig
    if not items or not math.isfinite(loss) or not math.isfinite(norm):
        raise ValueError("No finite replay measurements")
    args.output.mkdir(parents=True)
    with (args.output / "sample.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=items[0])
        w.writeheader()
        w.writerows(items)
    ratios = [
        r["change_in_old_grid_units"]
        for r in items
        if r["change_in_old_grid_units"] is not None
    ]
    prob = [r for r in items if r["p_upper"] is not None]
    pilot.atomic_json(
        args.output / "summary.json",
        dict(
            step=step + 1,
            replay_training_nll=loss,
            recorded_training_nll=expected["loss"],
            replay_gradient_norm=norm,
            recorded_gradient_norm=expected["norm"],
            exact_loss_match=(loss == expected["loss"]),
            exact_norm_match=(norm == expected["norm"]),
            relative_gradient_norm_difference=(norm - expected["norm"])
            / expected["norm"],
            scope="sampled repeat update from the saved checkpoint, same next batch",
            coordinates=len(items),
            with_directional_spacing=len(ratios),
            fraction_small_update=sum(0 < r < 0.5 for r in ratios) / len(ratios)
            if ratios
            else None,
            fraction_scale_changed=sum(r["scale_changed"] for r in items) / len(items),
            stochastic_coordinates=len(prob),
            predicted_upper_fraction=sum(r["p_upper"] for r in prob) / len(prob)
            if prob
            else None,
            actual_upper_fraction=sum(r["picked_upper"] for r in prob) / len(prob)
            if prob
            else None,
        ),
    )


if __name__ == "__main__":
    main()
