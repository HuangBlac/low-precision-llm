import json,statistics,time,torch
from model import Model
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
times={}
for mode in ['bf16','nvfp4']:
    torch.manual_seed(174438191)
    model=Model().cuda()
    x=torch.randint(0,16384,(64,513),device='cuda')
    opt=torch.optim.AdamW(model.parameters(),fused=True)
    dt=[]
    for _ in range(8):
        t=time.monotonic()
        opt.zero_grad(set_to_none=True)
        for row in x.split(8):
            loss=torch.nn.functional.cross_entropy(model(row[:,:-1],mode).flatten(0,1),row[:,1:].flatten())/8
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step();torch.cuda.synchronize()
        dt.append(time.monotonic()-t)
    times[mode]=dt
    print(mode,dt,flush=True)
print(json.dumps(dict(steps=times,parameters=sum(p.numel() for p in model.parameters()),gpu=torch.cuda.get_device_name())),flush=True)
