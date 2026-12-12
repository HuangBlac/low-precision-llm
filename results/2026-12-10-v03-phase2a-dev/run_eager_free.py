"""Draw two-seed eager W3 continuations on the original development prefixes."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, CompressedTensorsConfig

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--base", required=True)
parser.add_argument("--w3", required=True)
parser.add_argument("--manifest", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
tok = AutoTokenizer.from_pretrained(args.base)
cfg = AutoConfig.from_pretrained(args.w3)
quantization = cfg.quantization_config
if isinstance(quantization, dict):
    quantization = CompressedTensorsConfig.from_dict(quantization)
quantization.dequantize = True
cfg.quantization_config = quantization
model = AutoModelForCausalLM.from_pretrained(
    args.w3, config=cfg, dtype=torch.bfloat16, attn_implementation="eager",
    device_map={"": "cuda"},
).eval()
assert model.model.layers[-1].mlp.gate_proj.weight.dtype == torch.bfloat16
rows = [r for line in args.manifest.read_text().splitlines() if (r := json.loads(line))["position_type"] == "pivot"]
assert len(rows) == 12
pad_id = tok.eos_token_id
max_input = max(len(r["input_token_ids"]) for r in rows)
padded = [[pad_id] * (max_input - len(r["input_token_ids"])) + r["input_token_ids"] for r in rows]
input_ids = torch.tensor(padded, dtype=torch.long, device="cuda")
mask = torch.tensor([[0] * (max_input-len(r["input_token_ids"])) + [1] * len(r["input_token_ids"])
                     for r in rows], dtype=torch.long, device="cuda")
with torch.inference_mode(), args.out.open("x") as out:
    for seed in (174438191, 135725581):
        torch.manual_seed(seed)
        output = model.generate(input_ids, attention_mask=mask, do_sample=True, temperature=0.6,
                                top_p=0.95, top_k=20, max_new_tokens=256, pad_token_id=pad_id)
        for row, tokens in zip(rows, output[:, max_input:].tolist(), strict=True):
            out.write(json.dumps({"problem_id": row["problem_id"], "seed": seed,
                                  "input_sha256": row["input_sha256"], "token_ids": tokens,
                                  "output": tok.decode(tokens)}, ensure_ascii=False) + "\n")
        out.flush()
        print("generated", len(rows), "rows, seed", seed, flush=True)
