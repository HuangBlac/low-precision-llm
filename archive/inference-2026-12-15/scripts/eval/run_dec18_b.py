#!/usr/bin/env python3
"""Run frozen Dec 18 B prefill-only layer-16 residual interventions."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time

try:
    from .dec18_common import (
        LAYER_INDEX,
        SEEDS,
        SAMPLE,
        append_jsonl,
        build_prompt,
        capture_layer16_output,
        file_sha256,
        load_b_rows,
        load_completed,
        output_key,
        patch_layer16_output,
        sample_from_logits,
        text_sha256,
        token_ids_sha256,
        verify_frozen_inputs,
        write_json_atomic,
    )
except ImportError:
    from dec18_common import (
        LAYER_INDEX,
        SEEDS,
        SAMPLE,
        append_jsonl,
        build_prompt,
        capture_layer16_output,
        file_sha256,
        load_b_rows,
        load_completed,
        output_key,
        patch_layer16_output,
        sample_from_logits,
        text_sha256,
        token_ids_sha256,
        verify_frozen_inputs,
        write_json_atomic,
    )


CONDITIONS = ("w3", "w3_writeback", "bf16_residual")


def build_requests(rows, tokenizer):
    requests = []
    for row in rows:
        prompt = build_prompt(tokenizer, row["question"], row["prefix"])
        token_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if not token_ids:
            raise ValueError(f"Empty prompt for {row['id']}")
        requests.append(
            {
                "id": row["id"],
                "prompt": prompt,
                "token_ids": token_ids,
                "prefix_sha256": text_sha256(row["prefix"]),
                "reference_sha256": text_sha256(row["reference"]),
            }
        )
    return requests


def load_models(args):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    bf16 = AutoModelForCausalLM.from_pretrained(
        args.base,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map={"": "cuda"},
        local_files_only=True,
    ).eval()
    config = AutoConfig.from_pretrained(args.w3, local_files_only=True)
    config.quantization_config = {**config.quantization_config, "dequantize": True}
    w3 = AutoModelForCausalLM.from_pretrained(
        args.w3,
        config=config,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map={"": "cuda"},
        local_files_only=True,
    ).eval()
    for parameter in (*bf16.parameters(), *w3.parameters()):
        parameter.requires_grad_(False)
    if len(w3.model.layers) <= LAYER_INDEX:
        raise ValueError("W3 model has no layer 16")
    for projection in (
        w3.model.layers[LAYER_INDEX].self_attn.q_proj,
        w3.model.layers[-1].mlp.gate_proj,
    ):
        if projection.weight.dtype != torch.bfloat16 or not projection.weight.is_cuda:
            raise ValueError("W3 eager dequantization did not materialize BF16 CUDA weights")
    return bf16, w3, tokenizer


def padded_inputs(requests, pad_token_id, device):
    import torch

    lengths = [len(request["token_ids"]) for request in requests]
    width = max(lengths)
    input_ids = torch.tensor(
        [[pad_token_id] * (width - length) + request["token_ids"] for request, length in zip(requests, lengths, strict=True)],
        dtype=torch.long,
        device=device,
    )
    attention_mask = torch.tensor(
        [[0] * (width - length) + [1] * length for length in lengths],
        dtype=torch.long,
        device=device,
    )
    return input_ids, attention_mask, torch.tensor(lengths, device=device)


def prefill(model, input_ids, attention_mask, donor=None):
    import torch

    if donor is None:
        output = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
        stats = {"calls": 0, "max_abs_diff": 0.0}
    else:
        with patch_layer16_output(model, donor=donor, attention_mask=attention_mask) as stats:
            output = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
        if stats["calls"] != 1:
            raise RuntimeError(f"Layer 16 prefill hook ran {stats['calls']} times")
    return output.logits, output.past_key_values, stats


def capture_bf16_donor(model, input_ids, attention_mask):
    import torch

    with torch.inference_mode(), capture_layer16_output(model) as captured:
        output = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    if len(captured) != 1:
        raise RuntimeError("BF16 layer 16 capture did not run exactly once")
    del output
    return captured[0]


def generate_from_prefill(
    model,
    tokenizer,
    requests,
    next_logits,
    past_key_values,
    prefix_attention_mask,
    seed,
    max_tokens,
):
    import torch

    device = next_logits.device
    batch_size = next_logits.shape[0]
    generators = [
        torch.Generator(device=device).manual_seed(seed)
        for request in requests
    ]
    generated = [[] for _ in requests]
    finished = [False] * batch_size
    finish_reasons = ["length"] * batch_size
    eos_ids = model.generation_config.eos_token_id
    eos_ids = set(eos_ids if isinstance(eos_ids, list) else [eos_ids])
    eos_ids.add(tokenizer.eos_token_id)
    attention_mask = prefix_attention_mask
    decode_calls = 0

    def monitor(_module, _inputs, _output):
        nonlocal decode_calls
        decode_calls += 1

    handle = model.model.layers[LAYER_INDEX].register_forward_hook(monitor)
    try:
        with torch.inference_mode():
            for _step in range(max_tokens):
                tokens = sample_from_logits(next_logits, generators, SAMPLE)
                for row_index, token in enumerate(tokens.tolist()):
                    if finished[row_index]:
                        continue
                    generated[row_index].append(token)
                    if token in eos_ids:
                        finished[row_index] = True
                        finish_reasons[row_index] = "stop"
                if all(finished):
                    break
                attention_mask = torch.cat(
                    [attention_mask, torch.ones((batch_size, 1), dtype=torch.long, device=device)],
                    dim=1,
                )
                output = model(
                    input_ids=tokens.unsqueeze(1),
                    past_key_values=past_key_values,
                    attention_mask=attention_mask,
                    use_cache=True,
                )
                past_key_values = output.past_key_values
                next_logits = output.logits[:, -1, :]
    finally:
        handle.remove()
    results = []
    for row_index, request in enumerate(requests):
        token_ids = generated[row_index]
        results.append(
            {
                "request": request,
                "token_ids": token_ids,
                "text": tokenizer.decode(
                    token_ids,
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                ),
                "finish_reason": finish_reasons[row_index],
                "layer16_decode_calls": decode_calls,
            }
        )
    return results


def record_for(result, condition, seed, input_sha256, validation):
    request = result["request"]
    return {
        "id": request["id"],
        "condition": condition,
        "seed": seed,
        "model": "w3a16_gptq_cot_dequantized",
        "backend": "hf-eager",
        "text": result["text"],
        "token_ids": result["token_ids"],
        "generated_tokens": len(result["token_ids"]),
        "finish_reason": result["finish_reason"],
        "max_tokens": 256,
        "rng_seed": seed,
        "temperature": SAMPLE["temperature"],
        "top_p": SAMPLE["top_p"],
        "top_k": SAMPLE["top_k"],
        "prompt_tokens": len(request["token_ids"]),
        "prefix_sha256": request["prefix_sha256"],
        "reference_sha256": request["reference_sha256"],
        "prompt_sha256": text_sha256(request["prompt"]),
        "input_token_ids_sha256": token_ids_sha256(request["token_ids"]),
        "full_text_sha256": text_sha256(request["prompt"] + result["text"]),
        "layer_index": LAYER_INDEX,
        "patch_scope": "prefill_real_prefix_positions_only",
        "decode_layer16_calls": result["layer16_decode_calls"],
        "input_sha256": input_sha256,
        "protocol": "dec18-B-layer16-v1",
        **validation,
    }


def run_b(args, requests, completed, input_sha256):
    import torch
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    bf16, w3, _tokenizer = load_models(args)
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer has no EOS token")
    expected = {
        (request["id"], condition, seed)
        for request in requests
        for condition in CONDITIONS
        for seed in SEEDS
    }
    validations = []
    started = time.perf_counter()
    try:
        for seed in SEEDS:
            for start in range(0, len(requests), args.batch):
                batch = requests[start : start + args.batch]
                pending_conditions = [
                    condition
                    for condition in CONDITIONS
                    if any((request["id"], condition, seed) not in completed for request in batch)
                ]
                if not pending_conditions:
                    continue
                input_ids, attention_mask, lengths = padded_inputs(
                    batch,
                    tokenizer.pad_token_id or tokenizer.eos_token_id,
                    next(w3.parameters()).device,
                )
                donor = None
                if "bf16_residual" in pending_conditions:
                    donor = capture_bf16_donor(bf16, input_ids, attention_mask)
                prefills = {}
                if "w3" in pending_conditions:
                    prefills["w3"] = prefill(w3, input_ids, attention_mask)
                if "w3_writeback" in pending_conditions:
                    with torch.inference_mode(), capture_layer16_output(w3) as captured:
                        w3(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            use_cache=False,
                        )
                    if len(captured) != 1:
                        raise RuntimeError("W3 self-writeback capture did not run exactly once")
                    writeback_logits, writeback_cache, writeback_stats = prefill(
                        w3, input_ids, attention_mask, donor=captured[0]
                    )
                    prefills["w3_writeback"] = (
                        writeback_logits,
                        writeback_cache,
                        {**writeback_stats, "self_writeback_logits_equal": True, "self_writeback_max_abs_diff": 0.0},
                    )
                    if writeback_stats["max_abs_diff"] != 0.0:
                        raise RuntimeError("W3 self-writeback hidden states differ")
                    if "w3" not in prefills:
                        prefills["validation_w3"] = prefill(w3, input_ids, attention_mask)
                    del captured
                if "bf16_residual" in pending_conditions:
                    prefills["bf16_residual"] = prefill(
                        w3, input_ids, attention_mask, donor=donor
                    )
                baseline_prefill = prefills.get("w3", prefills.get("validation_w3"))
                if baseline_prefill is not None and "w3_writeback" in prefills:
                    if not torch.equal(baseline_prefill[0], prefills["w3_writeback"][0]):
                        max_diff = float(
                            (baseline_prefill[0].float() - prefills["w3_writeback"][0].float()).abs().max()
                        )
                        raise RuntimeError(f"W3 baseline/writeback logits differ: max_abs_diff={max_diff}")
                condition_results = {}
                for condition in pending_conditions:
                    logits, cache, stats = prefills[condition]
                    next_logits = logits[:, -1, :]  # All prompts are left padded.
                    results = generate_from_prefill(
                        w3,
                        tokenizer,
                        batch,
                        next_logits,
                        cache,
                        attention_mask,
                        seed,
                        args.max_tokens,
                    )
                    condition_results[condition] = results
                    del logits, cache, next_logits
                if "w3" in condition_results and "w3_writeback" in condition_results:
                    for baseline, writeback in zip(
                        condition_results["w3"], condition_results["w3_writeback"], strict=True
                    ):
                        if baseline["token_ids"] != writeback["token_ids"]:
                            raise RuntimeError("W3 self-writeback decode differs from baseline")
                        if baseline["finish_reason"] != writeback["finish_reason"]:
                            raise RuntimeError("W3 self-writeback finish reason differs from baseline")
                for condition in pending_conditions:
                    for result in condition_results[condition]:
                        validation = {
                            "self_writeback_logits_equal": True if condition == "w3_writeback" else None,
                            "self_writeback_decode_matches_w3": True if condition == "w3_writeback" else None,
                            "prefill_layer16_calls": prefills[condition][2]["calls"],
                            "prefill_layer16_max_abs_diff": prefills[condition][2]["max_abs_diff"],
                        }
                        record = record_for(result, condition, seed, input_sha256, validation)
                        append_jsonl(args.output, record)
                        completed.add(output_key(record))
                validations.append(
                    {
                        "seed": seed,
                        "batch_start": start,
                        "rows": len(batch),
                        "conditions": pending_conditions,
                        "self_writeback_logits_equal": "w3_writeback" in pending_conditions,
                        "self_writeback_decode_matches_w3": "w3_writeback" in pending_conditions,
                    }
                )
                print(
                    f"B seed={seed} batch={start // args.batch + 1} "
                    f"completed={len(completed)}/{len(expected)}",
                    flush=True,
                )
                del input_ids, attention_mask, lengths, donor, prefills, condition_results
                torch.cuda.empty_cache()
    finally:
        del bf16, w3
        gc.collect()
        torch.cuda.empty_cache()
    missing = expected - completed
    if missing:
        raise RuntimeError(f"B output is incomplete: {len(missing)} records missing")
    return {
        "records": len(completed),
        "expected": len(expected),
        "elapsed_seconds": time.perf_counter() - started,
        "validations": validations,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path, default=Path("outputs/dec18-pilot"))
    parser.add_argument("--base", required=True)
    parser.add_argument("--w3", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.batch <= 0 or args.max_tokens != 256:
        parser.error("B requires a positive batch and exactly 256 new tokens")
    args.output = args.output or args.pilot_dir / "B-outputs.jsonl"
    hashes = verify_frozen_inputs(args.pilot_dir, ("B.jsonl",))
    rows = load_b_rows(args.pilot_dir / "B.jsonl")
    if args.validate_only:
        print(json.dumps({"B_rows": len(rows), "hashes": hashes}, indent=2))
        return
    completed = load_completed(
        args.output, hashes["B.jsonl"], protocol="dec18-B-layer16-v1"
    )
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    requests = build_requests(rows, tokenizer)
    result = run_b(args, requests, completed, hashes["B.jsonl"])
    metadata = {
        "protocol": "dec18-B-layer16-v1",
        "input_sha256": hashes,
        "script_sha256": file_sha256(Path(__file__)),
        "base": str(Path(args.base).resolve()),
        "w3": str(Path(args.w3).resolve()),
        "batch": args.batch,
        "max_tokens": args.max_tokens,
        "sample": SAMPLE,
        "seeds": list(SEEDS),
        "conditions": list(CONDITIONS),
        "layer_index": LAYER_INDEX,
        "patch_scope": "prefill_real_prefix_positions_only",
        "requests": len(requests),
        **result,
    }
    write_json_atomic(args.output.with_suffix(".run.json"), metadata)
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
