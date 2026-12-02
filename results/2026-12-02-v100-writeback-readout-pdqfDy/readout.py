"""Compare two archived training endpoints, using the original fixed FP16 readout."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results/2026-12-01-eco-v100-sakiko"
sys.path[:0] = [str(ROOT / "experiments/eco_v100"), str(RUN / "checkpoint-transfer")]
import volta_model
from load_reference import load_reference


def load_direct(device):
    path = RUN / "checkpoints/sakiko-V100-F-step640-final-weights-only.pt"
    state = torch.load(path, mmap=True, weights_only=True, map_location="cpu")
    assert (state["step"], state["branch"], state["seed"]) == (640, "F", 135725581)
    weights = dict(state["model"])
    with torch.device("meta"):
        model = volta_model.Model(32128, 13, 1664, 13, 4608)
        for name, layer in list(model.named_modules()):
            if isinstance(layer, volta_model.Projection):
                codes = weights.pop(name + ".codes")
                scales = weights.pop(name + ".scale")
                weights[name + ".weight"] = (codes.view(torch.float8_e4m3fn).float() * scales).half()
                parent, _, child = name.rpartition(".")
                setattr(model.get_submodule(parent), child,
                        nn.Linear(layer.in_features, layer.out_features, bias=False, dtype=torch.float16))
    model.load_state_dict(weights, assign=True)
    return model.to(device).eval()


def predict(model, inputs, targets, device):
    with torch.autocast(device.type, dtype=torch.float16):
        logits = model(inputs).squeeze(0)
    scores = logits.float()
    return (F.cross_entropy(scores, targets, reduction="none").cpu().numpy(),
            scores.argmax(-1).cpu().numpy())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.stride <= 256:
        parser.error("stride must be between 1 and 256")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    windows = np.arange(0, 256, args.stride)
    with tarfile.open(RUN / "job.tgz") as archive:
        raw = archive.extractfile("job/validation.npy").read()
    data = np.load(io.BytesIO(raw), allow_pickle=False)
    assert data.size >= 256 * 512 + 1
    reference = load_reference(RUN / "checkpoints/sakiko-V100-A-step640-evaluation-weights.zip",
                               mode="fp16", device=device)
    direct = load_direct(device)
    print("Loaded both step-640 checkpoints", flush=True)
    records = []
    for i, window in enumerate(windows):
        start = int(window) * 512
        batch = torch.from_numpy(data[start:start + 513].astype(np.int64)).to(device)
        inputs, targets = batch[:-1].unsqueeze(0), batch[1:]
        loss_a, top_a = predict(reference, inputs, targets, device)
        loss_f, top_f = predict(direct, inputs, targets, device)
        records.append((loss_a, top_a, loss_f, top_f, data[start + 1:start + 513]))
        if (i + 1) % 32 == 0 or i == 0:
            print(f"Scored {i + 1}/{len(windows)} windows", flush=True)
    loss_a, top_a, loss_f, top_f, targets = (np.stack(group) for group in zip(*records))
    assert np.isfinite(loss_a).all() and np.isfinite(loss_f).all()
    delta = loss_f.astype(np.float64) - loss_a
    diverged = top_a != top_f
    a_correct, f_correct = top_a == targets, top_f == targets
    summary = dict(device=str(device), torch=str(torch.__version__), seed=135725581, step=640,
                   evaluator="FP16 operands, original C4 validation windows, fixed prefixes",
                   validation_file_sha256=hashlib.sha256(raw).hexdigest(), stride=args.stride,
                   windows=len(windows), tokens=int(delta.size),
                   reference_nll=float(loss_a.mean(dtype=np.float64)),
                   direct_nll=float(loss_f.mean(dtype=np.float64)), mean_delta=float(delta.mean()),
                   mean_absolute_delta=float(np.abs(delta).mean()),
                   fraction_positive=float((delta > 0).mean()),
                   top1_disagreements=int(diverged.sum()),
                   reference_only_correct=int((a_correct & ~f_correct).sum()),
                   direct_only_correct=int((f_correct & ~a_correct).sum()),
                   both_correct=int((f_correct & a_correct).sum()))
    np.savez_compressed(args.output / "tokens.npz", windows=windows, targets=targets,
                        reference_nll=loss_a, reference_top1=top_a, direct_nll=loss_f, direct_top1=top_f)
    with (args.output / "windows.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(("window", "reference_nll", "direct_nll", "mean_delta", "mean_absolute_delta",
                         "top1_disagreements"))
        for i, window in enumerate(windows):
            writer.writerow((window, loss_a[i].mean(dtype=np.float64), loss_f[i].mean(dtype=np.float64),
                             delta[i].mean(), np.abs(delta[i]).mean(), diverged[i].sum()))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
