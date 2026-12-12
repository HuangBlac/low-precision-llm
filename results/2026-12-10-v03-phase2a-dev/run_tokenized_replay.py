"""Run frozen tokenized Phase 2A development candidates using vLLM or HF."""
import argparse
import json
import math
from pathlib import Path
import sys
from time import perf_counter

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("backend", choices=("native-bf16", "native-w3", "eager-bf16", "eager-w3"))
parser.add_argument("--base", required=True)
parser.add_argument("--w3", required=True)
parser.add_argument("--manifest", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--repo", type=Path, required=True)
args = parser.parse_args()
sys.path.insert(0, str(args.repo / "scripts/eval"))
rows = [json.loads(line) for line in args.manifest.read_text().splitlines()]
is_w3 = args.backend.endswith("-w3")
checkpoint = args.w3 if is_w3 else args.base

prepared = []
for row in rows:
    prefix = row["input_token_ids"]
    for label, candidates in row["candidate_token_ids"].items():
        for index, continuation in enumerate(candidates):
            prepared.append((row, label, index, len(prefix), prefix + continuation))

started = perf_counter()
if args.backend.startswith("native"):
    from run_v3_phase1_behavior import build_engine
    from vllm import SamplingParams

    engine = build_engine("w3a16_gptq_cot" if is_w3 else "bf16", args.base, checkpoint, 18432, 174438191)
    loaded = perf_counter()
    outputs = engine.generate(
        [{"prompt_token_ids": ids} for _, _, _, _, ids in prepared],
        SamplingParams(max_tokens=1, temperature=0, prompt_logprobs=2),
        use_tqdm=False,
    )
    scored = []
    for (_, _, _, start, ids), output in zip(prepared, outputs, strict=True):
        assert list(output.prompt_token_ids) == ids
        steps = []
        for idx in range(start, len(ids)):
            candidates = output.prompt_logprobs[idx]
            target = ids[idx]
            ranked = sorted(candidates.items(), key=lambda pair: pair[1].logprob, reverse=True)
            steps.append({"token_id": target, "lp": float(candidates[target].logprob),
                          "top2": [(token, float(value.logprob)) for token, value in ranked[:2]]})
        scored.append(steps)
else:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(checkpoint)
    if is_w3:
        quantization = config.quantization_config
        if isinstance(quantization, dict):
            from transformers import CompressedTensorsConfig
            quantization = CompressedTensorsConfig.from_dict(quantization)
        quantization.dequantize = True
        config.quantization_config = quantization
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, config=config, dtype=torch.bfloat16, attn_implementation="eager",
        device_map={"": "cuda"},
    ).eval()
    layer = model.model.layers[-1]
    for weight in (layer.mlp.gate_proj.weight, layer.self_attn.q_proj.weight):
        assert weight.dtype == torch.bfloat16 and weight.ndim == 2 and weight.is_cuda
    residue = []
    hook = layer.post_attention_layernorm.register_forward_pre_hook(
        lambda _module, inputs: residue.append(inputs[0].float().norm(dim=-1).squeeze(0).tolist())
    )
    loaded = perf_counter()
    scored = []
    with torch.inference_mode():
        for _, _, _, start, ids in prepared:
            residue.clear()
            inputs = torch.tensor([ids[:-1]], dtype=torch.long, device="cuda")
            logits = model(inputs, use_cache=False).logits[0].float()
            log_probs = logits[start-1:].log_softmax(dim=-1)
            top_lps, top_ids = log_probs.topk(2, dim=-1)
            target_lps = log_probs[:, ids[start:]].diagonal().tolist()
            entropy = (
                -(log_probs.exp() * log_probs).sum(dim=-1)
            ).tolist()
            scored.append([
                {"token_id": token, "lp": lp, "top2": list(zip(top_id, top_lp)),
                 "entropy": ent, "residual_l2_mean": sum(residue[0][:start+i]) / (start+i)}
                for i, (token, lp, top_id, top_lp, ent) in enumerate(zip(
                    ids[start:], target_lps, top_ids.tolist(), top_lps.tolist(), entropy, strict=True
                ))
            ])
    hook.remove()

records = []
for (row, label, index, _, _), steps in zip(prepared, scored, strict=True):
    total = sum(item["lp"] for item in steps)
    if not math.isfinite(total):
        raise ValueError(f"{row['problem_id']}: non-finite score for {label}:{index}")
    records.append({
        "problem_id": row["problem_id"], "position_type": row["position_type"],
        "input_sha256": row["input_sha256"], "label": label, "index": index,
        "total_logp": total, "mean_logp": total / len(steps), "tokens": steps,
    })
with args.out.open("x") as out:
    json.dump({"backend": args.backend, "load_seconds": loaded - started,
               "replay_seconds": perf_counter() - loaded, "records": records}, out, indent=2)
print(args.backend, len(records), "candidate scores", flush=True)
