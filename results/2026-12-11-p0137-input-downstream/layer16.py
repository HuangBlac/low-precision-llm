"""Test the nonselected layer 16 alone in each otherwise native background."""
import torch
from safetensors import safe_open
import run

@torch.inference_mode()
def test(rest,q):
    model=run.make(rest,q)
    prefix='model.layers.16.'
    assert not any(n.startswith(prefix) for n in run.names)
    opposite='Q' if rest=='B' else 'B'
    keys=[k for k in run.index if k.startswith(prefix)]
    assert len(keys)>7
    for k in keys:
        n=k.removesuffix('.weight')
        if n+'.weight_packed' in q.keys():
            run.apply(model,n,opposite,q)
        elif opposite=='Q':
            model.get_parameter(k).copy_(q.get_tensor(k))
        else:
            with safe_open(str(run.base/run.index[k]),framework='pt') as f:
                model.get_parameter(k).copy_(f.get_tensor(k))
    result={}
    for s in 'QB':
        for n in run.names:run.apply(model,n,s,q)
        result[s]=run.margin(run.logits(model))
    result['restore_effect']=result['B']-result['Q']
    return result

with safe_open(str(run.quant),framework='pt') as q:
    values={}
    for rest in 'BQ':
        values[rest]=test(rest,q)
        torch.mps.empty_cache()
    run.save('layer16',values)
