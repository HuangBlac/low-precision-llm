"""Time fixed-length Qwen continuations with PyTorch MPS and the existing W8 projections."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import statistics
import time

import torch
from transformers import AutoModelForCausalLM, GenerationConfig

from evaluate_w8 import replace_projections


INPUT_TOKENS = 128
OUTPUT_TOKENS = 64
SEED = 174438191


def time_batches(model, prompts):
    config = GenerationConfig(
        min_new_tokens=OUTPUT_TOKENS,
        max_new_tokens=OUTPUT_TOKENS,
        do_sample=False,
        use_cache=True,
        pad_token_id=model.config.eos_token_id,
        eos_token_id=None,
    )
    trials = []
    for prompt in prompts:
        torch.mps.synchronize()
        start = time.perf_counter()
        tokens = model.generate(
            input_ids=prompt,
            attention_mask=torch.ones_like(prompt),
            generation_config=config,
            logits_to_keep=1,
        )
        torch.mps.synchronize()
        elapsed = time.perf_counter() - start
        output_tokens = tokens.shape[-1] - prompt.shape[-1]
        if output_tokens != OUTPUT_TOKENS:
            raise RuntimeError(f"Expected {OUTPUT_TOKENS} output tokens, got {output_tokens}")
        trials.append({"seconds": elapsed, "output_tokens": len(prompt) * output_tokens})
    measured = trials[2:]
    return {
        "warmup_trials": trials[:2],
        "timed_trials": measured,
        "median_batch_ms": statistics.median(row["seconds"] for row in measured) * 1000,
        "output_tokens_per_second": sum(row["output_tokens"] for row in measured)
        / sum(row["seconds"] for row in measured),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        parser.error("Apple GPU via MPS is required")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="eager",
        local_files_only=True,
    ).eval().to("mps")
    generator = torch.Generator().manual_seed(SEED)
    prompts = {
        batch: torch.randint(256, 150_000, (6, batch, INPUT_TOKENS), generator=generator).to("mps")
        for batch in (1, 4)
    }
    torch.manual_seed(SEED)
    report = {
        "snapshot": args.model.name,
        "torch": torch.__version__,
        "transformers": version("transformers"),
        "device": "mps",
        "attention": "eager",
        "input_tokens": INPUT_TOKENS,
        "output_tokens": OUTPUT_TOKENS,
        "seed": SEED,
        "variants": {},
    }
    for label in ("BF16", "W8"):
        projections = 0
        if label == "W8":
            projections = replace_projections(model.cpu())
            model.to("mps")
        report["variants"][label] = {"quantized_projections": projections, "batch": {}}
        for batch, group in prompts.items():
            result = time_batches(model, group)
            report["variants"][label]["batch"][batch] = result
            print(label, batch, result["output_tokens_per_second"], flush=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
