"""Evaluate paired WikiText-2 blocks. Use --blocks 0 to score all blocks."""
import argparse
import json
import math
from huggingface_hub import hf_hub_download, snapshot_download

import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# gpt-fast quantize.py, commit 6ecad9b5b6b987d17ac4303965545873d0192086.
# The Qwen adaptation adds the original projection bias AFTER rescaling.
class WeightOnlyInt8Linear(nn.Module):
    def __init__(self, linear):
        super().__init__()
        w = linear.weight.detach().float()
        scale = (w.abs().amax(dim=1) / 127.5).clamp_min(torch.finfo(w.dtype).eps)
        q = (w / scale[:, None]).round().clamp(-128, 127).to(torch.int8)
        self.register_buffer("weight", q)
        self.register_buffer("scales", scale.to(linear.weight.dtype))
        self.register_buffer("bias", linear.bias.detach() if linear.bias is not None else None)

    def forward(self, x):
        output = F.linear(x, self.weight.to(x.dtype)) * self.scales
        return output if self.bias is None else output + self.bias


def replace_projections(model):
    projections = [(name, layer) for name, layer in model.model.layers.named_modules()
                   if isinstance(layer, nn.Linear)]
    expected = {
        f"{block}.{group}.{name}_proj"
        for block in range(model.config.num_hidden_layers)
        for group, names in (("self_attn", ("q", "k", "v", "o")), ("mlp", ("gate", "up", "down")))
        for name in names
    }
    if {name for name, _ in projections} != expected:
        raise ValueError("Qwen attention and MLP projections differ from the expected layout")
    for name, layer in projections:
        model.model.layers.set_submodule(name, WeightOnlyInt8Linear(layer))
    return len(projections)


def evaluate(model, ids, starts, context):
    losses = []
    for start in starts:
        tokens = ids[start:start + context].unsqueeze(0).to(model.device)
        logits = model(tokens, use_cache=False).logits[0, :-1].float()
        losses.append(F.cross_entropy(logits, tokens[0, 1:], reduction="sum").item())
    return losses


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Local Qwen2.5-0.5B checkpoint")
    parser.add_argument("--test", help="Local WikiText-2 raw test parquet")
    parser.add_argument("--blocks", type=int, default=0)
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and "L4" not in torch.cuda.get_device_name().split():
        raise RuntimeError(f"Expected NVIDIA L4, found {torch.cuda.get_device_name()}")
    if args.model is None:
        args.model = snapshot_download("Qwen/Qwen2.5-0.5B",
            revision="060db6499f32faf8b98477b0a26969ef7d8b9987",
            allow_patterns=["config.json", "tokenizer*.json", "model.safetensors"])
    if args.test is None:
        args.test = hf_hub_download("Salesforce/wikitext", repo_type="dataset",
            revision="b08601e04326c79dfdd32d625aee71d232d685c3",
            filename="wikitext-2-raw-v1/test-00000-of-00001.parquet")
    texts = pq.read_table(args.test, columns=["text"])["text"].to_pylist()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    ids = tokenizer("\n\n".join(texts), add_special_tokens=False, return_tensors="pt").input_ids[0]
    if args.context < 2 or args.blocks < 0 or len(ids) < 2:
        parser.error("Require context >= 2, blocks >= 0 and at least two tokens")
    starts = list(range(0, len(ids) - 1, args.context))
    if 0 < args.blocks < len(starts):
        indices = torch.linspace(0, len(starts) - 1, args.blocks).round().int()
        starts = [starts[i] for i in indices]
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                  attn_implementation="eager").eval()
    model.to(args.device)
    print(f"Scoring BF16 on {len(starts)} blocks", flush=True)
    baseline = evaluate(model, ids, starts, args.context)
    # CPU conversion also keeps float32 quantization independent of the accelerator.
    model.cpu()
    count = replace_projections(model)
    model.to(args.device)
    print(f"Scoring {count} W8 projections", flush=True)
    quantized = evaluate(model, ids, starts, args.context)
    targets = sum(min(args.context, len(ids) - i) - 1 for i in starts)
    a, b = sum(baseline) / targets, sum(quantized) / targets
    print(json.dumps(dict(device=args.device, projections=count, context=args.context,
                          gpu=torch.cuda.get_device_name() if args.device == "cuda" else None,
                          torch_version=torch.__version__, blocks=len(starts), corpus_tokens=len(ids), targets=targets, bf16_nll=a, w8_nll=b,
                          bf16_ppl=math.exp(a), w8_ppl=math.exp(b), delta_nll=b-a,
                          ppl_change_pct=100*math.expm1(b-a)), indent=2))


if __name__ == "__main__":
    main()
