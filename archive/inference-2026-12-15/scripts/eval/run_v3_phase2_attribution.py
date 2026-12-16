#!/usr/bin/env python3
"""Phase 2: teacher-forced decision margin g(h_L), first-order sensitivity S_l, and causal patching."""
import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path


def load_dequantized_w3_or_auto(w3_checkpoint):
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        w3_checkpoint, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager"
    )
    model.eval()
    return model


def sequence_logprob(model, prefix_ids, cand_ids):
    """Compute conditional sum and mean log-probability of cand_ids given prefix_ids."""
    import torch
    import torch.nn.functional as F

    full = torch.tensor([prefix_ids + cand_ids], dtype=torch.long, device="cuda")
    logits = model(full).logits[0]  # [seq_len, vocab]
    start = len(prefix_ids) - 1
    end = start + len(cand_ids)
    lp = F.log_softmax(logits[start:end].float(), dim=-1)
    targets = torch.tensor(cand_ids, dtype=torch.long, device="cuda")
    tok_lps = lp.gather(1, targets.unsqueeze(1)).squeeze(1)
    return tok_lps.sum(), tok_lps.mean()


def compute_margin_and_think(model, prefix_ids, fix_ids, anchor_ids, close_id, length_normalize=False):
    import torch

    sum_fix, mean_fix = sequence_logprob(model, prefix_ids, fix_ids)
    sum_anc, mean_anc = sequence_logprob(model, prefix_ids, anchor_ids)
    g = (mean_fix - mean_anc) if length_normalize else (sum_fix - sum_anc)

    inp = torch.tensor([prefix_ids], dtype=torch.long, device="cuda")
    with torch.no_grad():
        last_logits = model(inp).logits[0, -1, :].float()
        z_close = float(last_logits[close_id].item())
    return g, z_close


def linear_modules(model):
    import torch.nn as nn

    mods = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and any(
            k in name for k in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
        ):
            mods[name] = mod
    return mods


def compute_first_order_sensitivity(bf16_model, w3_model, prefix_ids, fix_ids, anchor_ids, length_normalize=False):
    """S_l = <grad_{a_l} g(h_L), Delta W_l x_l> evaluated on BF16 reference forward."""
    import torch

    bf_mods = linear_modules(bf16_model)
    w3_mods = linear_modules(w3_model)
    deltas = {}
    hooks = []
    cache_in = {}
    cache_out = {}

    def make_hook(name):
        def hook(mod, inp, out):
            cache_in[name] = inp[0].detach()
            out.retain_grad()
            cache_out[name] = out

        return hook

    for name, mod in bf_mods.items():
        hooks.append(mod.register_forward_hook(make_hook(name)))

    bf16_model.zero_grad(set_to_none=True)
    sum_fix, mean_fix = sequence_logprob(bf16_model, prefix_ids, fix_ids)
    sum_anc, mean_anc = sequence_logprob(bf16_model, prefix_ids, anchor_ids)
    g = (mean_fix - mean_anc) if length_normalize else (sum_fix - sum_anc)
    g.backward()

    for h in hooks:
        h.remove()

    scores = {}
    for name, bf_mod in bf_mods.items():
        w3_mod = w3_mods[name]
        x_l = cache_in[name]  # [1, seq, in_dim]
        grad_a = cache_out[name].grad  # [1, seq, out_dim]
        if grad_a is None:
            continue
        with torch.no_grad():
            # Compute (W3 - BF16) @ x_l directly via module forward on cached input
            y_bf = bf_mod(x_l)
            y_w3 = w3_mod(x_l)
            delta_out = (y_w3 - y_bf).float()
            s_l = float(torch.sum(grad_a.float() * delta_out).item())
            scores[name] = s_l
    bf16_model.zero_grad(set_to_none=True)
    return float(g.item()), scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--w3-checkpoint", required=True)
    parser.add_argument("--pivots", type=Path, required=True, help="JSONL with prefix_ids, fix_ids, anchor_ids, position_type")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--length-normalize", action="store_true")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    close_id = tokenizer.get_vocab()["</think>"]
    rows = [json.loads(l) for l in args.pivots.read_text(encoding="utf-8").splitlines() if l.strip()]

    bf16_model = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager"
    )
    bf16_model.eval()
    w3_model = load_dequantized_w3_or_auto(args.w3_checkpoint)

    agg_scores = defaultdict(list)
    records = []
    for row in rows:
        p_ids = row["prefix_ids"]
        f_ids = row["fix_ids"]
        a_ids = row["anchor_ids"]
        with torch.no_grad():
            g_bf, zc_bf = compute_margin_and_think(
                bf16_model, p_ids, f_ids, a_ids, close_id, args.length_normalize
            )
            g_w3, zc_w3 = compute_margin_and_think(
                w3_model, p_ids, f_ids, a_ids, close_id, args.length_normalize
            )
        g_ref, scores = compute_first_order_sensitivity(
            bf16_model, w3_model, p_ids, f_ids, a_ids, args.length_normalize
        )
        for name, val in scores.items():
            if row.get("position_type", "pivot") == "pivot":
                agg_scores[name].append(val)
        records.append(
            {
                "prefix_id": row["prefix_id"],
                "problem_id": row["problem_id"],
                "position_type": row.get("position_type", "pivot"),
                "g_bf16": float(g_bf.item()),
                "g_w3": float(g_w3.item()),
                "delta_g": float(g_w3.item() - g_bf.item()),
                "z_close_bf16": zc_bf,
                "z_close_w3": zc_w3,
            }
        )

    ranked = sorted(
        ((name, sum(vals) / len(vals)) for name, vals in agg_scores.items()),
        key=lambda x: x[1],
    )
    top_k = [{"module": n, "mean_S_l": s} for n, s in ranked[: args.top_k]]
    out_obj = {"records": records, "top_k_negative_sensitivity": top_k}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"n_records": len(records), "top5": top_k[:5]}, indent=2))


if __name__ == "__main__":
    main()
