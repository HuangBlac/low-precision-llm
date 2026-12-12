"""Evaluate the full next-token distribution on the frozen 2B validation prefixes."""
import argparse
from collections import defaultdict
from pathlib import Path
import json
import runpy
import tempfile
from zipfile import ZipFile

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM

SEED = 174438191
ARMS = ["bf16", "w3", "signed", "random_174438191"]


def load_json(path):
    return json.loads(path.read_text())


def unpack_function(wheel):
    # Use the original export format's unpacker, including cross-word 3-bit values.
    with ZipFile(wheel) as archive, tempfile.TemporaryDirectory() as directory:
        name = "compressed_tensors/compressors/pack_quantized/helpers.py"
        module = archive.extract(name, directory)
        return runpy.run_path(module)["unpack_from_int32"]


def score(model, rows, device, batch_size):
    vectors = {}
    samples = sorted(rows, key=lambda r: len(r["input_token_ids"]))
    for start in range(0, len(samples), batch_size):
        batch = samples[start:start + batch_size]
        lengths = [len(r["input_token_ids"]) for r in batch]
        ids = torch.zeros(len(batch), max(lengths), dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, row in enumerate(batch):
            ids[i, :lengths[i]] = torch.tensor(row["input_token_ids"])
            mask[i, :lengths[i]] = 1
        hidden = model.model(ids.to(device), attention_mask=mask.to(device), use_cache=False).last_hidden_state
        last = torch.stack([hidden[i, length-1] for i, length in enumerate(lengths)])
        logits = model.lm_head(last).cpu()
        for r, vector in zip(batch, logits):
            vectors[r["problem_id"]] = vector.clone()
    return torch.stack([vectors[r["problem_id"]] for r in rows])


@torch.inference_mode()
def main(args):
    root, release = args.repo, args.release
    a = root / "results/2026-12-11-v03-phase2a-independent"
    b = root / "results/2026-12-11-v03-phase2b-minloop/full"
    import itertools
    item = next(x for x in map(json.loads,(b/'free.jsonl').open()) if x['problem_id']=='math-test-f12afef49164445b601b' and x['arm']=='signed' and x['seed']==174438191)
    row = next(x for x in map(json.loads,(a/'tokenized.jsonl').open()) if x['problem_id']==item['problem_id'] and x['position_type']=='pivot')
    cut = 24
    assert item['token_ids'][cut-1:cut+2] == [20,23,15] and item['input_sha256']==row['input_sha256']
    rows=[dict(problem_id='case',input_token_ids=row['input_token_ids']+item['token_ids'][:cut])]
    groups = load_json(b / "selection.json")["selections"]
    base = release / "assets/Qwen3-4B"
    quant = release / "checkpoints/w3a16_gptq_cot/model.safetensors"
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16,
            attn_implementation="eager", local_files_only=True).eval().to(args.device)
    unpack = unpack_function(args.wheel)
    args.out.mkdir(exist_ok=True, parents=True)
    cache = args.out / "logits"
    cache.mkdir(exist_ok=True)
    base_parts = load_json(base / "model.safetensors.index.json")["weight_map"]
    with safe_open(str(quant), framework="pt") as q:
        names = sorted(k.removesuffix(".weight_packed") for k in q.keys() if k.endswith(".weight_packed"))
        assert len(names) == 252 and not any(k.endswith("weight_zero_point") for k in q.keys())
        for arm in ARMS:
            if arm == "w3":
                # Install all other checkpoint tensors too, including tied embedding weights.
                for k in q.keys():
                    if not k.endswith(".weight"):
                        continue
                    model.get_parameter(k).copy_(q.get_tensor(k))
                for n in names:
                    packed = q.get_tensor(n + ".weight_packed")
                    scale = q.get_tensor(n + ".weight_scale")
                    weight = model.get_submodule(n).weight
                    assert tuple(q.get_tensor(n+".weight_shape").tolist()) == tuple(weight.shape)
                    for lo in range(0,weight.shape[0],256):
                        sl = slice(lo,lo+256)
                        w = unpack(packed[sl],3,(packed[sl].shape[0],weight.shape[1]))
                        weight[sl].copy_((w.reshape(w.shape[0],-1,128)*scale[sl,:,None]).reshape_as(w))
            originals = {}
            for n in groups.get(arm,[]):
                k = n + ".weight"
                weight = model.get_submodule(n).weight
                originals[n] = weight.detach().cpu().clone()
                with safe_open(str(base / base_parts[k]), framework="pt") as f:
                    weight.copy_(f.get_tensor(k))
            vectors = score(model,rows,args.device,args.batch)
            assert torch.isfinite(vectors).all() and vectors.shape == (1,151936)
            torch.save(vectors,cache / (arm+".pt"))
            for n,w in originals.items():
                model.get_submodule(n).weight.copy_(w)
            print("completed",arm,flush=True)
if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ['repo','release','wheel','out']:
        parser.add_argument('--'+key,required=True,type=Path)
    parser.add_argument('--device',default='mps')
    parser.add_argument('--batch',type=int,default=4)
    main(parser.parse_args())
