"""Separate the attention branch, the residual bypass, and all computation following addition."""
import torch
from safetensors import safe_open
import run

@torch.inference_mode()
def cross(down,q):
    j=run.winner();n=run.names[j];l=run.layer(n)
    assert n.endswith('self_attn.o_proj') and n=='model.layers.12.self_attn.o_proj'
    model=run.make(down,q)
    block=model.model.layers[l]
    for k,name in enumerate(run.names):run.apply(model,name,'B' if k<j else 'Q',q)
    suffix=run.make_suffix(model)
    source={r:torch.load(run.out/f'{r}B.pt')[l].to('mps') for r in 'BQ'}
    x={r:torch.load(run.out/f'input_{r}.pt').to('mps') for r in 'BQ'}
    results={}
    checks=run.read(run.out/f'input_cross_{down}.json')
    for w in 'QB':
        run.apply(model,n,w,q)
        for donor in 'BQ':
            delta=block.self_attn.o_proj(x[donor])
            for bypass in 'BQ':
                # Exact Qwen3 layer wiring after o_proj: residual add, norm+MLP, residual add.
                post=source[bypass]+delta
                end=post+block.mlp(block.post_attention_layernorm(post))
                g=suffix(end,l+1)
                results[bypass+donor+w]=g
                if bypass==down:assert g==checks[donor+w],(g,checks[donor+w])
    run.save(f'attention_split_{down}',results)

with safe_open(str(run.quant),framework='pt') as q:
    for down in 'BQ':
        cross(down,q)
        torch.mps.empty_cache()
