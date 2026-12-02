"""CPU rounding probe for projection weight gradients at a fixed nanoGPT checkpoint."""
import copy
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

out = Path(__file__).resolve().parent
base = out.parents[1] / 'nanoGPT' / 'baseline'
sys.path.insert(0, str(base))
from model import GPT, GPTConfig

torch.set_num_threads(2)
checkpoint = base / 'out-cpu-reference' / 'ckpt.pt'
ck = torch.load(checkpoint, map_location='cpu', weights_only=True)
model = GPT(GPTConfig(**ck['model_args'])).eval()
model.load_state_dict(ck['model'])
opt = model.configure_optimizers(.1, .0001, (.9, .99), 'cpu')
opt.load_state_dict(ck['optimizer'])
tokens = torch.tensor(np.fromfile(base/'data/shakespeare_char/train.bin', dtype=np.uint16).astype(np.int64))
# Paired products use the same saved inputs and output gradients, with FP32 accumulation.
def operand(x, fmt):
    x = x.detach().to(torch.bfloat16).float()
    if fmt is None:
        return x
    scale = x.abs().max().clamp_min(1e-12) / torch.finfo(fmt).max
    return (x/scale).clamp(-torch.finfo(fmt).max, torch.finfo(fmt).max).to(fmt).float()*scale

layers = {n:m for n,m in model.named_modules() if isinstance(m,torch.nn.Linear) and n.startswith('transformer.h.')}
pairs = {}
def capture(name):
    def hook(module, inputs, output):
        x = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
        def save_grad(g):
            g = g.detach().reshape(-1, g.shape[-1])
            a = operand(g,None).T @ operand(x,None)
            b = operand(g,torch.float8_e5m2).T @ operand(x,torch.float8_e4m3fn)
            pairs[name] = a, b
        if output.requires_grad:
            output.register_hook(save_grad)
    return hook
for name, layer in layers.items():
    layer.register_forward_hook(capture(name))
def norm(tensors):
    return sum(t.double().square().sum().item() for t in tensors)**.5
def evaluate(seed):
    gen = torch.Generator().manual_seed(seed)
    vb = {n:opt.state[m.weight]['exp_avg_sq'].clone() for n,m in layers.items()}
    vf = {n:v.clone() for n,v in vb.items()}
    mom = {n:opt.state[m.weight]['exp_avg'].clone() for n,m in layers.items()}
    rows = []
    for t in range(1,65):
        idx = torch.randint(0,len(tokens)-65,(12,1),generator=gen) + torch.arange(64)
        model.zero_grad(set_to_none=True)
        model(tokens[idx],tokens[idx+1])[1].backward()
        assert pairs.keys()==layers.keys()
        for n,(b,f) in pairs.items():
            vgrad = f if t<=32 else b
            vb[n].mul_(.99).addcmul_(b,b,value=.01)
            vf[n].mul_(.99).addcmul_(vgrad,vgrad,value=.01)
            mom[n].mul_(.9).add_(b,alpha=.1)
        if t in (32,33,64):
            # Both histories see the same first moment; measure only v's contribution.
            correction1 = 1-.9**(int(next(iter(opt.state.values()))['step'])+t)
            correction2 = 1-.99**(int(next(iter(opt.state.values()))['step'])+t)
            def direction(v,n):
                return (mom[n]/correction1)/((v[n]/correction2).sqrt()+1e-8)
            ub = {n:direction(vb,n) for n in layers}
            uf = {n:direction(vf,n) for n in layers}
            rows.append(dict(seed=seed,step=t,
                v_rel_l2=norm(vf[n]-vb[n] for n in layers)/norm(vb.values()),
                update_rel_l2=norm(uf[n]-ub[n] for n in layers)/norm(ub.values())))
    return rows
rows = [r for seed in (11,22,33,44) for r in evaluate(seed)]
with (out/'probe.csv').open('w') as fp:
    writer = csv.DictWriter(fp,fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print(checkpoint.name,hashlib.sha256(checkpoint.read_bytes()).hexdigest(),json.dumps(rows))

# Follow an actual sequence of optimizer updates; swap only the second moment at the fork.
val_tokens = torch.tensor(np.fromfile(base/'data/shakespeare_char/val.bin', dtype=np.uint16).astype(np.int64))
val_starts = torch.linspace(0, len(val_tokens)-65, 256).round().long()
val_idx = val_starts[:,None] + torch.arange(64)

@torch.no_grad()
def validation():
    blocks = [model(val_tokens[i],val_tokens[i+1])[1].item() for i in val_idx.split(16)]
    return sum(blocks)/len(blocks)

def step_with_product(idx, use_fp8, shadow=None):
    model.zero_grad(set_to_none=True)
    model(tokens[idx],tokens[idx+1])[1].backward()
    for n,layer in layers.items():
        layer.weight.grad.copy_(pairs[n][int(use_fp8)])
    size = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    clip = min(1., 1./(float(size)+1e-6))
    if shadow is not None:
        for n in layers:
            reference_grad = pairs[n][0]*clip
            shadow[n].mul_(.99).addcmul_(reference_grad,reference_grad,value=.01)
    opt.step()

def continuation(seed):
    model.load_state_dict(ck['model'])
    opt.load_state_dict(copy.deepcopy(initial_opt))
    gen = torch.Generator().manual_seed(seed)
    plan = torch.randint(0,len(tokens)-65,(96,12,1),generator=gen) + torch.arange(64)
    shadow = {n:opt.state[m.weight]['exp_avg_sq'].clone() for n,m in layers.items()}
    for idx in plan[:32]:
        step_with_product(idx,True,shadow)
    weights = copy.deepcopy(model.state_dict())
    state = copy.deepcopy(opt.state_dict())
    loss_at_fork = validation()
    results = []
    for use_shadow in [False,True]:
        model.load_state_dict(weights)
        opt.load_state_dict(copy.deepcopy(state))
        if use_shadow:
            for n,m in layers.items():
                opt.state[m.weight]['exp_avg_sq'].copy_(shadow[n])
        assert validation()==loss_at_fork
        for t,idx in enumerate(plan[32:],1):
            step_with_product(idx,False)
            if t in (16,32,64):
                results.append(dict(seed=seed,steps_after_fork=t,shadow=int(use_shadow),validation_nll=validation()))
    return results

initial_opt = copy.deepcopy(ck['optimizer'])
# The hook collects gradients only for differentiable forward passes.
out_rows = [r for seed in (11,22,33,44) for r in continuation(seed)]
with (out/'continuation.csv').open('w') as fp:
    writer = csv.DictWriter(fp,fieldnames=out_rows[0].keys())
    writer.writeheader()
    writer.writerows(out_rows)
