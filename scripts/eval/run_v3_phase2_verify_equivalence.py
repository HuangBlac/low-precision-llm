#!/usr/bin/env python3
"""Phase 2 pre-flight check: verify dequantized HF eager logits vs real Humming/vLLM logits."""
import argparse
import json
from pathlib import Path


def dequantize_int3_group_weight(qweight, scales, zeros=None, group_size=128):
    """Dequantize packed/unpacked INT3 weights into BF16/FP32 for eager forward."""
    import torch

    # Supports compressed-tensors / GPTQ unpacked or packed layouts via compressed_tensors if present
    raise NotImplementedError("Use compressed_tensors or HF AutoModelForCausalLM dequant loader")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--w3-checkpoint", required=True)
    parser.add_argument("--prefixes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=8)
    args = parser.parse_args()

    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM
    from vllm import LLM, SamplingParams

    rows = [json.loads(l) for l in args.prefixes.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = rows[: args.max_samples]

    # 1. Real Humming/vLLM next-token top-k logprobs
    llm = LLM(
        model=args.w3_checkpoint,
        tokenizer=args.base,
        quantization="humming",
        dtype="bfloat16",
        max_model_len=18432,
        gpu_memory_utilization=0.45,
        enforce_eager=False,
        max_num_seqs=8,
        enable_prefix_caching=False,
    )
    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=None, logprobs=20)
    vllm_outs = llm.generate([{"prompt_token_ids": r["input_token_ids"]} for r in rows], sp, use_tqdm=False)
    vllm_top1 = [o.outputs[0].token_ids[0] for o in vllm_outs]
    vllm_lps = [o.outputs[0].logprobs[0] for o in vllm_outs]
    del llm
    torch.cuda.empty_cache()

    # 2. Load quantized model via Transformers / compressed-tensors in eager BF16
    hf_model = AutoModelForCausalLM.from_pretrained(
        args.w3_checkpoint, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager"
    )
    hf_model.eval()

    top1_matches = 0
    top20_kls = []
    with torch.no_grad():
        for row, v_top1, v_lp in zip(rows, vllm_top1, vllm_lps):
            inp = torch.tensor([row["input_token_ids"]], dtype=torch.long, device="cuda")
            logits = hf_model(inp).logits[0, -1, :].float()
            log_probs = F.log_softmax(logits, dim=-1)
            hf_top1 = int(torch.argmax(logits).item())
            top1_matches += int(hf_top1 == v_top1)
            # Compute KL over vLLM top-20 support (renormalized)
            toks = list(v_lp.keys())
            p_v = torch.tensor([v_lp[t].logprob for t in toks], device="cuda")
            p_v = torch.softmax(p_v, dim=0)
            q_hf = torch.softmax(logits[toks], dim=0)
            kl = float(torch.sum(p_v * (torch.log(p_v + 1e-12) - torch.log(q_hf + 1e-12))).item())
            top20_kls.append(kl)

    report = {
        "n_samples": len(rows),
        "top1_agreement": top1_matches / len(rows),
        "mean_top20_kl": sum(top20_kls) / len(top20_kls),
        "max_top20_kl": max(top20_kls),
        "passed_alignment": (top1_matches / len(rows) >= 0.85) and (sum(top20_kls) / len(top20_kls) <= 0.05),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
