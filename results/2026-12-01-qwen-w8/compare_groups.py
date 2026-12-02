import argparse
import csv
import json
import math
from pathlib import Path

import evaluate_w8 as base
import torch
import transformers

parser = argparse.ArgumentParser()
parser.add_argument("--model", type=Path, required=True)
parser.add_argument("--test", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--blocks", type=int, default=32)
args = parser.parse_args()
device = "mps"
context = 512
args.output.mkdir(parents=True, exist_ok=True)
texts = base.pq.read_table(args.test, columns=["text"])["text"].to_pylist()
tokenizer = base.AutoTokenizer.from_pretrained(args.model)
ids = tokenizer("\n\n".join(texts), add_special_tokens=False, return_tensors="pt").input_ids[0]
starts = list(range(0, len(ids) - 1, context))
if 0 < args.blocks < len(starts):
    starts = [starts[i] for i in torch.linspace(0, len(starts)-1, args.blocks).round().int()]
targets = [min(context, len(ids)-s)-1 for s in starts]
totals = {}
block_losses = {}
with torch.inference_mode():
    for group in ["bf16", "attention", "mlp", "both"]:
        model = base.AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, attn_implementation="eager").eval()
        layers = model.model.layers
        linear = [(n, m) for n, m in layers.named_modules() if isinstance(m, torch.nn.Linear)]
        if group == "both":
            count = base.replace_projections(model)
        elif group == "bf16":
            count = 0
        else:
            key = "self_attn" if group == "attention" else "mlp"
            selected = [(n, m) for n, m in linear if n.split(".")[1] == key]
            count = len(selected)
            assert count == len(layers) * (4 if group == "attention" else 3)
            for name, module in selected:
                layers.set_submodule(name, base.WeightOnlyInt8Linear(module))
        bytes_stored = sum(t.numel()*t.element_size() for t in list(model.parameters())+list(model.buffers()))
        print(group, count, len(starts), flush=True)
        model.to(device)
        losses = base.evaluate(model, ids, starts, context)
        block_losses[group] = losses
        nll = sum(losses) / sum(targets)
        delta = nll - totals.get("bf16", {}).get("nll", nll)
        totals[group] = dict(projections=count, model_tensor_bytes=bytes_stored, nll=nll,
                             ppl=math.exp(nll), delta_nll=delta, ppl_change_pct=100*math.expm1(delta))
        print(group, totals[group], flush=True)
        del model, layers, linear
        torch.mps.empty_cache()
summary = dict(model="Qwen2.5-0.5B Base", revision=args.model.name,
               dataset="WikiText-2 raw test", device=device, torch=torch.__version__,
               transformers=transformers.__version__, context=context, blocks=len(starts),
               targets=sum(targets), corpus_tokens=len(ids), results=totals)
(args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
with (args.output / "blocks.csv").open("w") as f:
    writer = csv.writer(f)
    writer.writerow(["start_token", "targets"] + [f"{k}_summed_nll" for k in totals])
    writer.writerows(zip(starts, targets, *block_losses.values()))
