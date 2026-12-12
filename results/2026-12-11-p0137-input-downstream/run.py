"""P0137: residual-stream crossover and path-ordered input/weight interventions."""
import argparse
import json
from pathlib import Path
import runpy
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM

out=Path(__file__).resolve().parent
prior=out.parent/'2026-12-11-40-first-error-replay'
orig=out.parent/'2026-12-11-v03-phase2b-minloop/full'
source=Path.home()/'.local/share/low-precision-llm/releases/reasoning-a100-20261209'
base=source/'assets/Qwen3-4B'
quant=source/'checkpoints/w3a16_gptq_cot/model.safetensors'
wheel=Path.home()/'.local/share/gpu-env/releases/reasoning-a100-quant-20261209/wheels/compressed_tensors-0.20.1-py3-none-any.whl'
lib=runpy.run_path(str(prior/'replay.py'))
unpack=lib['unpack_function'](wheel)
def read(path): return json.loads(path.read_text())
index=read(base/'model.safetensors.index.json')['weight_map']
cases=read(prior/'positions.json')
i=next(i for i,x in enumerate(cases) if x['id']=='P0137')
assert cases[i]['target_id']==16
ids=torch.tensor([cases[i]['input_ids']],device='mps')
mask=torch.ones_like(ids)
order=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']
def layer(n):return int(n.split('.')[2])
names=sorted(read(orig/'selection.json')['selections']['signed'],key=lambda n:(layer(n),order.index(n.split('.')[-1])))
def save(name,value):
    (out/(name+'.json')).write_text(json.dumps(value,indent=2))
def margin(z):
    z=z.float().flatten()
    return (z[16]-z[15]).item()
def qcopy(model,n,q):
    w=model.get_submodule(n).weight
    packed=q.get_tensor(n+'.weight_packed')
    scales=q.get_tensor(n+'.weight_scale')
    assert tuple(q.get_tensor(n+'.weight_shape').tolist())==tuple(w.shape)
    for j in range(0,len(w),256):
        sl=slice(j,j+256)
        v=unpack(packed[sl],3,(len(packed[sl]),w.shape[1]))
        w[sl].copy_((v.reshape(len(v),-1,128)*scales[sl,:,None]).reshape_as(v))
def apply(model,n,precision,q):
    if precision=='Q':
        qcopy(model,n,q)
    else:
        k=n+'.weight'
        with safe_open(str(base/index[k]),framework='pt') as f:model.get_submodule(n).weight.copy_(f.get_tensor(k))
def make(rest,q):
    model=AutoModelForCausalLM.from_pretrained(base,torch_dtype=torch.bfloat16,attn_implementation='eager',local_files_only=True).eval().to('mps')
    if rest=='Q':
        for k in q.keys():
            if k.endswith('.weight'):model.get_parameter(k).copy_(q.get_tensor(k))
        for k in q.keys():
            if k.endswith('.weight_packed'):qcopy(model,k.removesuffix('.weight_packed'),q)
    return model
def logits(model):
    h=model.model(ids,attention_mask=mask,use_cache=False).last_hidden_state
    return model.lm_head(h[:,-1]).cpu()
def original(rest,selected):
    if rest=='B' and selected=='Q':
        v=torch.load(out.parent/'2026-12-11-four-new-rank-flips/reverse.pt')
        return v['logits'][v['cases'].index('P0137')]
    a={('B','B'):'bf16',('Q','B'):'signed',('Q','Q'):'w3'}[rest,selected]
    return torch.load(prior/'logits'/f'{a}.pt')[i]
def capture(model):
    states=[];hooks=[]
    def take(m,args):states.append(args[0].detach().cpu())
    for m in [*model.model.layers,model.model.norm]:hooks.append(m.register_forward_pre_hook(take))
    try:z=logits(model)
    finally:
        for h in hooks:h.remove()
    assert len(states)==37
    return z,states
def stage1(model,rest,q):
    if rest=='B':
        for n in names:apply(model,n,'Q',q)
    z,states=capture(model)
    assert torch.equal(z[0],original(rest,'Q'))
    torch.save(states,out/f'{rest}Q.pt')
    path=[margin(z)]
    for n in names:
        apply(model,n,'B',q)
        path.append(margin(logits(model)))
    z,states=capture(model)
    assert torch.equal(z[0],original(rest,'B')) and margin(z)==path[-1]
    torch.save(states,out/f'{rest}B.pt')
    save(f'path_{rest}',dict(names=names,margins=path))
def winner():
    b=read(out/'path_B.json')['margins'];q=read(out/'path_Q.json')['margins']
    return max(range(25),key=lambda j:abs(q[j+1]-q[j]-b[j+1]+b[j]))
def make_suffix(model):
    kwargs=[]
    def keep(m,args,kw): kwargs.append(dict(kw))
    hooks=[m.register_forward_pre_hook(keep,with_kwargs=True) for m in model.model.layers]
    try:logits(model)
    finally:
        for h in hooks:h.remove()
    assert len(kwargs)==36 and all(k['past_key_values'] is None for k in kwargs)
    def suffix(h,cut):
        h=h.to('mps')
        for j in range(cut,36):h=model.model.layers[j](h,**kwargs[j])
        return margin(model.lm_head(model.model.norm(h)[:,-1]).cpu())
    return suffix
def grid(model,rest,q):
    suffix=make_suffix(model)
    pool={(r,s):torch.load(out/f'{r}{s}.pt') for r in 'BQ' for s in 'BQ'}
    other='Q' if rest=='B' else 'B'
    results={}
    for s in 'QB':
        for n in names:apply(model,n,s,q)
        natural=margin(original(rest,s))
        for cut in range(37):
            if cut in [0,8,20,30,35,36]:
                assert suffix(pool[rest,s][cut],cut)==natural
            results[f'{s}_{cut}']=suffix(pool[other,s][cut],cut)
        print('completed cuts',rest,s,flush=True)
    save('grid_'+rest,results)
def prepare_local(model,rest,q):
    j=winner();n=names[j]
    for k,name in enumerate(names):apply(model,name,'B' if k<j else 'Q',q)
    captured=[]
    h=model.get_submodule(n).register_forward_pre_hook(lambda m,a: captured.append(a[0].detach().cpu()))
    try:z=logits(model)
    finally:h.remove()
    assert len(captured)==1 and margin(z)==read(out/f'path_{rest}.json')['margins'][j]
    torch.save(captured[0],out/f'input_{rest}.pt')
def local_matrix(model,rest,q):
    j=winner();n=names[j];block=layer(n)
    for k,name in enumerate(names):apply(model,name,'B' if k<j else 'Q',q)
    results={}
    states={}
    for donor in 'BQ':
        x=torch.load(out/f'input_{donor}.pt').to('mps')
        for s in 'QB':
            apply(model,n,s,q)
            h=model.get_submodule(n).register_forward_pre_hook(lambda m,a:(x,))
            h2=model.model.layers[block].register_forward_hook(lambda m,a,v: states.update({donor+s:v.detach().cpu()}))
            try:results[donor+s]=margin(logits(model))
            finally:h.remove();h2.remove()
        if donor==rest:
            assert [results[donor+s] for s in 'QB']==read(out/f'path_{rest}.json')['margins'][j:j+2]
    torch.save(states,out/f'local_states_{rest}.pt')
    save('input_cross_'+rest,results)
def downstream(model,rest,q):
    j=winner();cut=layer(names[j])+1
    # Subsequent selected weights have not yet been restored on the ordered path.
    for k,n in enumerate(names):apply(model,n,'B' if k<j else 'Q',q)
    suffix=make_suffix(model);values={}
    for env in 'BQ':
        states=torch.load(out/f'local_states_{env}.pt')
        for k,h in states.items():
            values[env+k]=suffix(h,cut)
            if env==rest:assert values[env+k]==read(out/f'input_cross_{env}.json')[k]
    save('downstream_'+rest,values)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['stage1','grid','prepare_local','local_matrix','downstream'])
    parser.add_argument('rest',choices=['B','Q'])
    args=parser.parse_args()
    with torch.inference_mode(),safe_open(str(quant),framework='pt') as q:
        model=make(args.rest,q)
        globals()[args.phase](model,args.rest,q)
        print('done',args.phase,args.rest,flush=True)
