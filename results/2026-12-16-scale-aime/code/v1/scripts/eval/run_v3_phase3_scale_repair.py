#!/usr/bin/env python3
"""Phase 3: bilateral-constrained per-group scale fine-tuning with frozen INT3 codes."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--w3-checkpoint", required=True)
    parser.add_argument("--attribution", type=Path, required=True)
    parser.add_argument("--dev-pivots", type=Path, required=True)
    parser.add_argument("--dev-normal", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--max-rel-delta", type=float, default=0.05)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--kl-weight", type=float, default=1.0)
    args = parser.parse_args()

    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM

    attr = json.loads(args.attribution.read_text(encoding="utf-8"))
    target_modules = {item["module"] for item in attr["top_k_negative_sensitivity"][: args.top_k]}
    if not target_modules:
        raise ValueError("No target modules found in attribution report")

    bf16_model = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    bf16_model.eval()
    for p in bf16_model.parameters():
        p.requires_grad_(False)

    w3_model = AutoModelForCausalLM.from_pretrained(
        args.w3_checkpoint, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    w3_model.eval()
    for p in w3_model.parameters():
        p.requires_grad_(False)

    # Identify scale parameters belonging to target_modules
    scale_params = []
    init_scales = {}
    for name, param in w3_model.named_parameters():
        if any(name.startswith(m + ".") for m in target_modules) and "scale" in name:
            param.requires_grad_(True)
            scale_params.append((name, param))
            init_scales[name] = param.detach().clone()

    if not scale_params:
        raise RuntimeError(
            "No scale parameters matched target_modules; verify compressed-tensors layout before training."
        )

    pivots = [json.loads(l) for l in args.dev_pivots.read_text(encoding="utf-8").splitlines() if l.strip()]
    normals = [json.loads(l) for l in args.dev_normal.read_text(encoding="utf-8").splitlines() if l.strip()]

    opt = torch.optim.Adam([p for _, p in scale_params], lr=args.lr)
    logs = []
    for step in range(args.steps):
        piv = pivots[step % len(pivots)]
        norm = normals[step % len(normals)]
        opt.zero_grad()

        # Left constraint: restore g(h_L) = logP(fix) - logP(anchor)
        p_ids = piv["prefix_ids"]
        fix_ids = piv["fix_ids"]
        anc_ids = piv["anchor_ids"]

        def seq_lp(model, pfx, cand):
            full = torch.tensor([pfx + cand], dtype=torch.long, device="cuda")
            logits = model(full).logits[0]
            st = len(pfx) - 1
            lp = F.log_softmax(logits[st : st + len(cand)].float(), dim=-1)
            tgt = torch.tensor(cand, dtype=torch.long, device="cuda")
            return lp.gather(1, tgt.unsqueeze(1)).squeeze(1).mean()

        with torch.no_grad():
            g_ref = seq_lp(bf16_model, p_ids, fix_ids) - seq_lp(bf16_model, p_ids, anc_ids)
        g_w3 = seq_lp(w3_model, p_ids, fix_ids) - seq_lp(w3_model, p_ids, anc_ids)
        loss_pivot = F.relu(g_ref - g_w3)

        # Right constraint: KL preservation on normal long reasoning prefixes
        n_inp = torch.tensor([norm["input_token_ids"]], dtype=torch.long, device="cuda")
        with torch.no_grad():
            p_ref = F.log_softmax(bf16_model(n_inp).logits[0, -1, :].float(), dim=-1)
        q_w3 = F.log_softmax(w3_model(n_inp).logits[0, -1, :].float(), dim=-1)
        loss_kl = F.kl_div(q_w3, p_ref, log_target=True, reduction="sum")

        loss = loss_pivot + args.kl_weight * loss_kl
        loss.backward()
        opt.step()

        # Project scales back into positive [1 - max_rel_delta, 1 + max_rel_delta] trust region
        with torch.no_grad():
            for name, param in scale_params:
                s0 = init_scales[name]
                lo = torch.clamp(s0 * (1.0 - args.max_rel_delta), min=1e-6)
                hi = s0 * (1.0 + args.max_rel_delta)
                param.copy_(torch.clamp(param, min=lo, max=hi))

        logs.append(
            {
                "step": step,
                "loss_pivot": float(loss_pivot.item()),
                "loss_kl": float(loss_kl.item()),
                "g_ref": float(g_ref.item()),
                "g_w3": float(g_w3.item()),
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    w3_model.save_pretrained(args.output_dir / "checkpoint")
    (args.output_dir / "train_log.json").write_text(
        json.dumps({"target_modules": sorted(target_modules), "logs": logs}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved repaired checkpoint to {args.output_dir / 'checkpoint'}")


if __name__ == "__main__":
    main()
