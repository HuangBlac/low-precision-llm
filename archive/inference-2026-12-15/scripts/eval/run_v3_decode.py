"""Phase 0B fixed-length throughput on one existing checkpoint at a time."""
import argparse
from pathlib import Path

from run_vllm_overthinking import generate, make_engine, read_rows, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("base")
    parser.add_argument("group", choices=["bf16", "w3a16_gptq_cot", "w4a16_awq"])
    parser.add_argument("checkpoint")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    import torch
    from vllm import SamplingParams

    prompts = sorted(read_rows(args.prompts), key=lambda row: (
        len(row["prompt_token_ids"]), row["problem_id"],
    ))
    if len(prompts) < 32:
        raise ValueError("Phase 0B requires at least 32 prompts")
    start = (len(prompts) - 32) // 2
    prompts = prompts[start:start + 32]
    job = dict(model=args.base, revision=None, max_num_seqs=32,
               enforce_eager=False, seed=135725581)
    engine = make_engine(job, args.group, args.checkpoint)
    params = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, seed=job["seed"],
                            min_tokens=2048, max_tokens=2048, ignore_eos=True,
                            detokenize=False)
    warmup = SamplingParams(max_tokens=8, ignore_eos=True, detokenize=False)
    generate(engine, prompts, warmup)
    outputs, seconds = generate(engine, prompts, params)
    if any(len(row.token_ids) != 2048 for row in outputs):
        raise RuntimeError("Fixed-length run did not generate 2048 tokens per prompt")
    free, total = torch.cuda.mem_get_info()
    cache = getattr(getattr(engine.llm_engine, "vllm_config", None), "cache_config", None)
    blocks = getattr(cache, "num_gpu_blocks", None)
    block_size = getattr(cache, "block_size", None)
    write_json(args.output, dict(group=args.group, checkpoint=args.checkpoint,
                                 gpu=torch.cuda.get_device_name(0),
                                 prompt_ids=[row["problem_id"] for row in prompts],
                                 tokens=32 * 2048, wall_time_s=seconds,
                                 throughput_tok_s=32 * 2048 / seconds,
                                 timing="warmed generation including prefill, without detokenization",
                                 gpu_memory_used_bytes_after_run=total - free,
                                 kv_cache_gpu_blocks=blocks, kv_cache_block_size=block_size))


if __name__ == "__main__":
    main()
