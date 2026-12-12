"""Quantize the selected 25 weights in BF16 at four archived digit decisions."""
from pathlib import Path
import json
import runpy
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM

out = Path(__file__).resolve().parent
previous = out.parent / '2026-12-11-40-first-error-replay'
original = out.parent / '2026-12-11-v03-phase2b-minloop/full'
lib = runpy.run_path(str(previous / 'replay.py'))
load = lib['load_json']
release = Path.home()/'.local/share/low-precision-llm/releases/reasoning-a100-20261209'
wheel = Path.home()/'.local/share/gpu-env/releases/reasoning-a100-quant-20261209/wheels/compressed_tensors-0.20.1-py3-none-any.whl'
selection = load(original/'selection.json')['selections']['signed']
assert len(set(selection)) == len(selection) == 25
cases = ['P0137', 'P0221', 'P0267', 'P0452']
anchors = load(previous/'positions.json')
indexes = [next(i for i,r in enumerate(anchors) if r['id']==k) for k in cases]
rows = [dict(problem_id=anchors[i]['id'],input_token_ids=anchors[i]['input_ids']) for i in indexes]
unpack = lib['unpack_function'](wheel)

with torch.inference_mode():
    model = AutoModelForCausalLM.from_pretrained(release/'assets/Qwen3-4B',torch_dtype=torch.bfloat16,attn_implementation='eager',local_files_only=True).eval().to('mps')
    baseline = lib['score'](model, rows, 'mps', 1)
    before = torch.load(previous/'logits/bf16.pt')[indexes]
    assert torch.equal(baseline,before), (baseline-before).abs().max()
    with safe_open(str(release/'checkpoints/w3a16_gptq_cot/model.safetensors'),framework='pt') as q:
        for name in selection:
            w = model.get_submodule(name).weight
            pack = q.get_tensor(name+'.weight_packed')
            scales = q.get_tensor(name+'.weight_scale')
            assert tuple(q.get_tensor(name+'.weight_shape').tolist()) == tuple(w.shape)
            for lo in range(0,len(w),256):
                sl=slice(lo,lo+256)
                v=unpack(pack[sl],3,(len(pack[sl]),w.shape[1]))
                w[sl].copy_((v.reshape(len(v),-1,128)*scales[sl,:,None]).reshape_as(v))
    reverse = lib['score'](model, rows, 'mps', 1)
    assert torch.isfinite(reverse).all()
    torch.save(dict(cases=cases,logits=reverse),out/'reverse.pt')
