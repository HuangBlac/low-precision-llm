"""Offline scale-only training for the frozen symmetric Qwen3-4B GPTQ release."""
import argparse
import hashlib
import json
import math
import shutil
import time
from pathlib import Path

import torch
from torch import nn
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM
from phase2b_prefix_kl import unpack_function
from run_aime_baseline import read_rows, write_json
from scale_objectives import pair_weights, token_loss

BASE_SHA = '5b38e06e2d6278ff012c8d41fc8d55258667f47dc0d0ba150d587780ff4c5086'
LOW, HIGH = math.log(.98), math.log(1.02)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


class ScaleLinear(nn.Module):
    def __init__(self, codes, scales, max_rel=0.02):
        super().__init__()
        if codes.shape != (scales.size(0), scales.size(1)*128) or codes.dtype != torch.int8:
            raise ValueError('unexpected unpacked shape or dtype')
        self.max_rel = float(max_rel)
        self.register_buffer('codes', codes.reshape(*scales.shape,128))
        self.register_buffer('initial', scales)
        self.u = nn.Parameter(torch.zeros_like(scales, dtype=torch.float32))

    def scale(self):
        raw = self.initial.float()*self.u.exp()
        rounded = raw.to(self.initial.dtype)
        # Keep the *stored* value within bounds even at a BF16 bin edge.
        with torch.no_grad():
            ratio = rounded.float()/self.initial.float()
            fixed = torch.where((ratio < 1.0 - self.max_rel) | (ratio > 1.0 + self.max_rel),
                                torch.nextafter(rounded, self.initial), rounded)
        return (raw + (fixed.float()-raw).detach()).to(self.initial.dtype)

    def forward(self, x):
        w = self.codes * self.scale().unsqueeze(-1)
        return nn.functional.linear(x, w.flatten(1))


def install(model, path, wheel, device, max_rel=0.02):
    unpack = unpack_function(wheel)
    model.requires_grad_(False)
    groups = {}
    with safe_open(path,framework='pt') as f, torch.no_grad():
        names = [k.removesuffix('.weight_packed') for k in f.keys() if k.endswith('.weight_packed')]
        if len(names)!=252 or any(k.endswith('weight_zero_point') for k in f.keys()):
            raise ValueError('not the expected W3 layout')
        for k in f.keys():
            if k.endswith('.weight'):
                model.get_parameter(k).copy_(f.get_tensor(k))
        for name in names:
            shape = tuple(f.get_tensor(name+'.weight_shape').tolist())
            if shape != model.get_submodule(name).weight.shape:
                raise ValueError(name)
            pack = f.get_tensor(name+'.weight_packed').to(device)
            s = f.get_tensor(name+'.weight_scale').to(device)
            q = unpack(pack,3,shape)
            layer = ScaleLinear(q,s,max_rel=max_rel)
            model.set_submodule(name,layer)
            groups[name+'.weight_scale'] = layer
    return groups


def export(src, out, groups, max_rel=0.02):
    out.mkdir()
    for p in src.iterdir():
        if p.is_file() and p.suffix not in ('.safetensors','.bin'):
            shutil.copyfile(p,out/p.name)
    name = 'model.safetensors'
    low, high = math.log(1.0 - max_rel), math.log(1.0 + max_rel)
    with safe_open(src/name, framework='pt') as f, torch.no_grad():
        params = {k:f.get_tensor(k) for k in f.keys()}
        changed = total = bound = 0
        patch = {}
        for k,m in groups.items():
            new = m.scale().cpu()
            base = params[k]
            if not torch.equal(base,m.initial.cpu()) or not torch.all((base>0)&torch.isfinite(new)):
                raise ValueError(k)
            if (new.float()/base.float()-1).abs().max() > max_rel + 1e-6:
                raise ValueError('scale bound exceeded')
            total += new.numel()
            changed += int((new!=base).sum())
            bound += int(((m.u<=low)|(m.u>=high)).sum())
            params[k] = patch[k] = new
        if not changed:
            raise ValueError('no stored scale changed')
        save_file(params,out/name,metadata=f.metadata())
        save_file(patch,out.parent/'scales.safetensors',metadata={'base_sha256':sha(src/name)})
        with safe_open(out/name,framework='pt') as reread:
            if set(reread.keys()) != set(f.keys()):
                raise ValueError('key mismatch')
            for k in f.keys():
                if not torch.equal(reread.get_tensor(k),patch[k] if k in patch else f.get_tensor(k)):
                    raise ValueError(k)
    return dict(changed=changed,total=total,bound=bound,sha256=sha(out/name))


def sequence(model,pair,side,teacher=None):
    prompt = pair['prompt']
    start = len(prompt)+pair['prefix']
    ids = torch.tensor(prompt+pair[side],device=model.device,dtype=torch.long)
    if not 0 < start < ids.numel():
        raise ValueError('empty suffix')
    def hidden(net):
        return net.model(input_ids=ids[None,:-1],use_cache=False).last_hidden_state[0,start-1:]
    targets = ids[start:]
    th = head = None
    if teacher is not None:
        with torch.no_grad():
            th = hidden(teacher)
            head = teacher.lm_head
    return token_loss(hidden(model),model.lm_head,targets,th,head)


def optimize(model,groups,pairs,arm,teacher,log):
    if not pairs or arm not in ('positive','preference','kl') or (arm=='kl')!=(teacher is not None):
        raise ValueError('invalid training setup')
    params = [m.u for m in groups.values()]
    if {id(p) for p in params} != {id(p) for p in model.parameters() if p.requires_grad}:
        raise ValueError('trainable parameters must be exactly the scales')
    opt = torch.optim.Adam(params,lr=.001)
    sides = ('pos',) if arm=='positive' else ('pos','neg')
    def evaluate(p):
        with torch.no_grad():
            return [float(sequence(model,p,s)) for s in sides]
    ref = [evaluate(p) for p in pairs] if arm=='preference' else None
    for epoch in range(2):
        for offset in range(0,len(pairs),4):
            opt.zero_grad(set_to_none=True)
            batch = pairs[offset:offset+4]
            metrics = []
            for i,p in enumerate(batch,offset):
                delta = []
                if arm=='preference':
                    delta = [a-b for a,b in zip(ref[i],evaluate(p),strict=True)]
                    weights = pair_weights(*delta)
                else:
                    weights = (1.5,) if arm=='positive' else (.5,.5)
                losses = []
                for side,weight in zip(sides,weights,strict=True):
                    loss = sequence(model,p,side,teacher)
                    losses.append(float(loss.detach()))
                    (loss*(weight/len(batch))).backward()
                metrics.append(dict(id=p['problem_id'],losses=losses,delta=delta,weights=weights))
            norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            if not norm or any(p.grad is None for p in params):
                raise RuntimeError('missing scale gradient')
            opt.step()
            with torch.no_grad():
                for p in params:
                    p.clamp_(LOW,HIGH)
            log(dict(epoch=epoch,offset=offset,norm=float(norm),batch=metrics))


def main():
    ap = argparse.ArgumentParser()
    for key in ('base','w3','pairs','wheel','out'):
        ap.add_argument('--'+key,type=Path,required=True)
    ap.add_argument('--arm',choices=['positive','preference','kl','c2'],required=True)
    a = ap.parse_args()
    torch.manual_seed(174438191)
    if sha(a.w3/'model.safetensors')!=BASE_SHA or '0.20.1' not in a.wheel.name:
        raise ValueError('wrong baseline or unpacker')
    pairs = read_rows(a.pairs)
    a.out.mkdir(parents=True,exist_ok=False)
    max_rel = 0.01 if a.arm=='c2' else 0.02
    def load():
        return AutoModelForCausalLM.from_pretrained(a.base,dtype=torch.bfloat16,local_files_only=True,
                    attn_implementation='sdpa').eval().requires_grad_(False)
    model = load()
    groups = install(model,a.w3/'model.safetensors',a.wheel,'cuda',max_rel=max_rel)
    model.cuda()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.train()
    if model.config.attention_dropout != 0:
        raise ValueError('disable dropout')
    teacher = load().cuda() if a.arm=='kl' else None
    torch.cuda.synchronize()
    start = time.monotonic()
    c2_meta = None
    with (a.out/'steps.jsonl').open('x') as f:
        def log(row):
            row['seconds'] = time.monotonic()-start
            print(json.dumps(row,allow_nan=False),file=f,flush=True)
            print(a.arm,row['epoch'],row['offset'],row['seconds'],flush=True)
        if a.arm=='c2':
            from scale_c2 import train_c2
            c2_meta = train_c2(model,groups,pairs,log,max_rel=max_rel)
        elif a.arm=='kl' and 'positions' in pairs[0]:
            from scale_teacher import train_teacher
            train_teacher(model,groups,pairs,teacher,log)
        else:
            optimize(model,groups,pairs,a.arm,teacher,log)
    torch.cuda.synchronize()
    scored_tokens = (c2_meta['scored_tokens'] if c2_meta is not None else
        2*sum(len(p['positions']) if 'positions' in p else
            sum(len(p[s])-p['prefix'] for s in (['pos'] if a.arm=='positive' else ['pos','neg']))
            for p in pairs))
    info = dict(arm=a.arm,pairs_sha256=sha(a.pairs),pairs=len(pairs),seconds=time.monotonic()-start,
                peak_bytes=torch.cuda.max_memory_allocated(),base_sha256=BASE_SHA,
                scored_tokens=scored_tokens,max_rel=max_rel)
    info.update(export(a.w3,a.out/'model',groups,max_rel=max_rel))
    write_json(a.out/'train.json',info)
    print(info)


if __name__=='__main__':
    main()
