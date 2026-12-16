#!/usr/bin/env python3
"""Run frozen Dec 18 A prefixes with native Humming W3."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time

try:
    from .dec18_common import (
        SEEDS,
        SAMPLE,
        append_jsonl,
        build_prompt,
        file_sha256,
        load_a_rows,
        load_completed,
        output_key,
        text_sha256,
        token_ids_sha256,
        verify_frozen_inputs,
        write_json_atomic,
    )
except ImportError:
    from dec18_common import (
        SEEDS,
        SAMPLE,
        append_jsonl,
        build_prompt,
        file_sha256,
        load_a_rows,
        load_completed,
        output_key,
        text_sha256,
        token_ids_sha256,
        verify_frozen_inputs,
        write_json_atomic,
    )


CONDITIONS = ("original", "correct", "paraphrase")
MODELS = ("w3a16_gptq_cot",)


def build_requests(rows, tokenizer, max_model_len: int, max_tokens: int):
    requests = []
    for condition in CONDITIONS:
        for row in rows:
            prefix = row[condition]
            prompt = build_prompt(tokenizer, row["question"], prefix)
            token_ids = tokenizer.encode(prompt, add_special_tokens=False)
            if not token_ids:
                raise ValueError(f"Empty prompt for {row['id']}/{condition}")
            remaining = max_model_len - len(token_ids)
            if remaining <= 0:
                raise ValueError(f"Prompt exceeds context for {row['id']}/{condition}")
            declared_tokens = row.get(condition + "_tokens")
            if declared_tokens is not None:
                actual_tokens = len(tokenizer.encode(prefix, add_special_tokens=False))
                if int(declared_tokens) != actual_tokens:
                    raise ValueError(
                        f"Prefix token count differs for {row['id']}/{condition}: "
                        f"{declared_tokens} != {actual_tokens}"
                    )
            requests.append(
                {
                    "id": row["id"],
                    "condition": condition,
                    "prompt": prompt,
                    "token_ids": token_ids,
                    "prefix_sha256": text_sha256(prefix),
                    "max_tokens": min(max_tokens, remaining),
                }
            )
    return requests


def build_engine(model_name, base, checkpoint, max_model_len, batch):
    import os
    from vllm import LLM

    options = {}
    if model_name == "w3a16_gptq_cot":
        if any(
            os.environ.get(key)
            for key in ("VLLM_HUMMING_ONLINE_QUANT_CONFIG", "VLLM_HUMMING_INPUT_QUANT_CONFIG")
        ):
            raise RuntimeError("Unset Humming quantization overrides for W3A16")
        options["quantization"] = "humming"
    return LLM(
        model=checkpoint,
        tokenizer=base,
        dtype="bfloat16",
        max_model_len=max_model_len,
        gpu_memory_utilization=0.90,
        kv_cache_dtype="auto",
        enforce_eager=False,
        max_num_seqs=batch,
        enable_prefix_caching=False,
        generation_config="vllm",
        seed=SEEDS[0],
        **options,
    )


def run_native(args, requests, completed, input_sha256):
    import torch
    from transformers import AutoTokenizer
    from vllm import SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    expected = {
        (request["id"], request["condition"], seed)
        for request in requests
        for seed in SEEDS
    }
    started = time.perf_counter()
    for model_name in MODELS:
        checkpoint = args.w3 if model_name == "w3a16_gptq_cot" else args.base
        print(f"loading {model_name}", flush=True)
        engine = build_engine(
            model_name, args.base, checkpoint, args.max_model_len, args.batch
        )
        try:
            for seed in SEEDS:
                for start in range(0, len(requests), args.batch):
                    batch = requests[start : start + args.batch]
                    pending = [
                        request
                        for request in batch
                        if (request["id"], request["condition"], seed) not in completed
                    ]
                    if not pending:
                        continue
                    params = [
                        SamplingParams(
                            max_tokens=request["max_tokens"],
                            seed=seed,
                            skip_special_tokens=False,
                            **SAMPLE,
                        )
                        for request in pending
                    ]
                    outputs = engine.generate(
                        [{"prompt_token_ids": request["token_ids"]} for request in pending],
                        params,
                        use_tqdm=False,
                    )
                    if len(outputs) != len(pending):
                        raise RuntimeError("vLLM returned an incomplete batch")
                    for request, output in zip(pending, outputs, strict=True):
                        if list(output.prompt_token_ids) != request["token_ids"]:
                            raise ValueError("vLLM prompt token ids changed")
                        if not output.finished or len(output.outputs) != 1:
                            raise RuntimeError("vLLM output did not finish")
                        result = output.outputs[0]
                        record = {
                            "id": request["id"],
                            "condition": request["condition"],
                            "seed": seed,
                            "model": model_name,
                            "backend": "native-humming" if model_name == "w3a16_gptq_cot" else "native-bf16",
                            "text": result.text,
                            "token_ids": list(result.token_ids),
                            "generated_tokens": len(result.token_ids),
                            "finish_reason": result.finish_reason,
                            "max_tokens": request["max_tokens"],
                            "rng_seed": seed,
                            "temperature": SAMPLE["temperature"],
                            "top_p": SAMPLE["top_p"],
                            "top_k": SAMPLE["top_k"],
                            "prompt_tokens": len(request["token_ids"]),
                            "prefix_sha256": request["prefix_sha256"],
                            "prompt_sha256": text_sha256(request["prompt"]),
                            "input_token_ids_sha256": token_ids_sha256(request["token_ids"]),
                            "full_text_sha256": text_sha256(request["prompt"] + result.text),
                            "input_sha256": input_sha256,
                            "protocol": "dec18-A-native-v1",
                        }
                        append_jsonl(args.output, record)
                        completed.add(output_key(record))
                    print(
                        f"A {model_name} seed={seed} batch={start // args.batch + 1} "
                        f"completed={len(completed)}/{len(expected)}",
                        flush=True,
                    )
        finally:
            del engine
            gc.collect()
            torch.cuda.empty_cache()
    missing = expected - completed
    if missing:
        raise RuntimeError(f"A output is incomplete: {len(missing)} records missing")
    return {
        "records": len(completed),
        "expected": len(expected),
        "elapsed_seconds": time.perf_counter() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path, default=Path("outputs/dec18-pilot"))
    parser.add_argument("--base", required=True)
    parser.add_argument("--w3", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.batch <= 0 or args.max_tokens <= 0 or args.max_model_len <= 0:
        parser.error("Batch and token limits must be positive")
    args.output = args.output or args.pilot_dir / "A-outputs.jsonl"
    hashes = verify_frozen_inputs(args.pilot_dir, ("A.jsonl",))
    rows = load_a_rows(args.pilot_dir / "A.jsonl")
    if args.validate_only:
        print(json.dumps({"A_rows": len(rows), "hashes": hashes}, indent=2))
        return
    completed = load_completed(
        args.output, hashes["A.jsonl"], protocol="dec18-A-native-v1"
    )
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    requests = build_requests(
        rows, tokenizer, args.max_model_len, args.max_tokens
    )
    result = run_native(args, requests, completed, hashes["A.jsonl"])
    metadata = {
        "protocol": "dec18-A-native-v1",
        "input_sha256": hashes,
        "script_sha256": file_sha256(Path(__file__)),
        "base": str(Path(args.base).resolve()),
        "w3": str(Path(args.w3).resolve()),
        "batch": args.batch,
        "max_model_len": args.max_model_len,
        "max_tokens": args.max_tokens,
        "sample": SAMPLE,
        "seeds": list(SEEDS),
        "conditions": list(CONDITIONS),
        "models": list(MODELS),
        "requests": len(requests),
        **result,
    }
    write_json_atomic(args.output.with_suffix(".run.json"), metadata)
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
