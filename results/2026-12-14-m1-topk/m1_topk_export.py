"""Export aligned Qwen3 BF16 and unpacked W3 raw logits for the 12b pilot."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM

from m1_cpu_smoke import install_w3

SEED = 174438191
REF_HASH = "d21dedac7ba508acc1dd28429b4c50ce2d26d9db0a0fcb1163c9ec37c760e155"
W3_HASH = "5b38e06e2d6278ff012c8d41fc8d55258667f47dc0d0ba150d587780ff4c5086"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def replay(model, sequence, n):
    logits = model(sequence[:, :-1], use_cache=False).logits[0, n-1:]
    if logits.shape != (sequence.size(1) - n, 151936) or not torch.isfinite(logits).all():
        raise ValueError("Invalid replay")
    b = logits.bfloat16()
    if not torch.equal(logits, b.to(logits.dtype)):
        raise ValueError("Lossy BF16 conversion")
    return b.contiguous().view(torch.uint16).numpy().copy()


@torch.inference_mode()
def main(args):
    start = time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    assets = args.release / "assets"
    quant = args.release / "checkpoints/w3a16_gptq_cot/model.safetensors"
    if digest(args.refs) != REF_HASH or digest(quant) != W3_HASH:
        raise ValueError("Unexpected reference or W3 checkpoint")
    hashes = {}
    for line in (assets / "manifest.sha256").read_text().splitlines():
        expected, name = line.split()
        if name.startswith("Qwen3-4B/"):
            if digest(assets / name) != expected:
                raise ValueError(name)
            hashes[name] = expected
    if sum(name.endswith(".safetensors") for name in hashes) != 3:
        raise ValueError("Missing model shards")
    rows = [json.loads(x) for x in args.refs.read_text().splitlines()]
    model = AutoModelForCausalLM.from_pretrained(assets / "Qwen3-4B", dtype=torch.bfloat16,
                                                attn_implementation="eager", local_files_only=True).eval()
    args.out.mkdir(parents=True, exist_ok=False)
    records, batch = [], []
    for row in rows:
        prompt = torch.tensor([row["prompt_token_ids"]])
        n = prompt.shape[1]
        gen = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                             max_new_tokens=16, do_sample=True, temperature=0.6, top_k=20,
                             top_p=0.95, return_dict_in_generate=True, output_logits=True)
        seq = gen.sequences
        p = replay(model, seq, n)
        matched = (torch.from_numpy(p[:3]).view(torch.bfloat16).argmax(-1)
                   == torch.cat(gen.logits[:3]).argmax(-1)).tolist()
        repeat = replay(model, seq, n)
        if len(matched) != 3 or not all(matched) or not np.array_equal(p, repeat):
            raise ValueError((row["problem_id"], matched, "check replay"))
        records.append(dict(problem_id=row["problem_id"], tokens=seq[0, n:].tolist(),
                            top1_match=matched, replay_identical=True))
        batch.append((seq, n, p))
        print("BF16", len(batch), row["problem_id"], round(time.monotonic()-start, 2), flush=True)
    install_w3(model, quant, args.wheel)
    for i, (seq, n, p) in enumerate(batch):
        q = replay(model, seq, n)
        path = args.out / f"{i:02d}.npz"
        np.savez_compressed(path, p=p, q=q)
        records[i]["sha256"] = digest(path)
        print("W3", i+1, round(time.monotonic()-start, 2), flush=True)
    info = dict(records=records, seed=SEED, refs_sha256=REF_HASH, w3_sha256=W3_HASH,
                model_hashes=hashes, unpack_wheel_sha256=digest(args.wheel), torch=torch.__version__,
                transformers=transformers.__version__, numpy=np.__version__, seconds=time.monotonic()-start)
    (args.out / "index.json").write_text(json.dumps(info, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("refs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--release", type=Path, default=Path.home() /
                        ".local/share/low-precision-llm/releases/reasoning-a100-20261209")
    parser.add_argument("--wheel", type=Path, default=Path.home() /
                        ".local/share/gpu-env/releases/reasoning-quant-v1/wheels/compressed_tensors-0.20.1-py3-none-any.whl")
    main(parser.parse_args())
