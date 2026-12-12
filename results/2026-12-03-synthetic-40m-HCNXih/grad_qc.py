"""Recheck first-step gradients using double precision for long-vector reduction."""
from pathlib import Path
import json,statistics
import numpy as np,torch
from run import out,root,setup,update
data=np.memmap(root/'corpus/train.u16',dtype='<u2',mode='r')
for f in sorted(out.glob('bench-*.json')):
    v=json.loads(f.read_text())
    if not v['ok']:continue
    mode,n,cache=v['mode'],v['microbatches'],v['cache_forward_weight']
    net,opt=setup();loss,norm=update(net,opt,data,1,mode,n,cache)
    g=torch.cat([q.grad.detach().flatten().cpu() for q in net.parameters()])
    import hashlib
    assert hashlib.sha256(g.numpy().tobytes()).hexdigest()==v['first_grad_sha256']
    z=torch.load(out/f'refgrad-{mode}.pt',map_location='cpu',weights_only=True)
    # Sum in chunks to keep host memory bounded.
    gg=zz=gz=dd=0.
    for a,b in zip(g.split(262144),z.split(262144)):
        a=a.double();b=b.double();gg+=a.dot(a).item();zz+=b.dot(b).item()
        gz+=a.dot(b).item();d=a-b;dd+=d.dot(d).item()
    v['grad_cos']=gz/(gg*zz)**.5;v['grad_rel']=(dd/zz)**.5
    f.write_text(json.dumps(v,indent=2));print('verified',mode,n,cache,v['grad_cos'],flush=True)
    if mode=='bf16':assert v['grad_rel']<.001
    if n==json.loads((out/'selected.json').read_text())['microbatches'] and mode=='nvfp4':assert v['grad_cos']>=.90
    del g,z,net,opt;torch.cuda.empty_cache()
