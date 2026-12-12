"""Measure microbatch shapes or train a paired-seed model on the frozen stream."""
import argparse,csv,hashlib,json,os,time,statistics,sys
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
from collections import defaultdict
import numpy as np,torch
from torch.nn import functional as F
import model as impl
from torch import nn
root=Path(__file__).resolve().parent;out=root/'output';out.mkdir(exist_ok=True)
meta=json.loads((root/'data.json').read_text())
def write(path,obj):path.write_text(json.dumps(obj,indent=2))
def hash_model(net):
    h=hashlib.sha256()
    for v in net.parameters():h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def setup():
    torch.manual_seed(meta['seed']);impl.qrng=np.random.default_rng(meta['seed'])
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    torch.use_deterministic_algorithms(True)
    net=impl.Model().cuda()
    groups=[dict(params=[q for q in net.parameters() if q.ndim==i],weight_decay=.1 if i==2 else 0.) for i in (2,1)]
    return net,torch.optim.AdamW(groups,lr=.001,betas=(.9,.95),fused=True)
def batch(data,at):
    seq=data[at:at+32769];n=len(seq)-1
    ids=torch.zeros(32769,device='cuda',dtype=torch.long)
    ids[:n+1]=torch.from_numpy(seq.astype(np.int64)).cuda()
    x=ids[:-1].view(64,512);y=ids[1:].clone();y[n:]=-100
    return x,y.view(64,512),n
def update(net,opt,data,step,mode,count,cache):
    x,y,n=batch(data,(step-1)*32768)
    for g in opt.param_groups:g['lr']=.001*min(1,step/max(1,round(.02*meta['steps'])),(meta['steps']-step)/max(1,round(.2*meta['steps'])))
    opt.zero_grad(set_to_none=True);impl.forward_weight_cache={} if cache else None
    nll=0.
    try:
        for a,b in zip(x.chunk(count),y.chunk(count)):
            loss=F.cross_entropy(net(a,mode).flatten(0,1),b.flatten(),reduction='sum')/n
            loss.backward();nll+=loss.detach()
    finally:impl.forward_weight_cache=None
    norm=nn.utils.clip_grad_norm_(net.parameters(),1.)
    opt.step()
    return nll.item(),norm.item()
def bench(mode,count,cache,train):
    label=f'{mode}-{count}-{int(cache)}';path=out/f'bench-{label}.json'
    result=dict(mode=mode,microbatches=count,cache_forward_weight=cache)
    try:
        net,opt=setup();ts=[];ref=out/f'refgrad-{mode}.pt'
        for step in range(1,11):
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();t=time.monotonic()
            loss,norm=update(net,opt,train,step,mode,count,cache)
            torch.cuda.synchronize();ts.append(time.monotonic()-t)
            if step==1:
                g=torch.cat([q.grad.detach().flatten().cpu() for q in net.parameters()])
                if count==8 and not cache:torch.save(g,ref)
                z=torch.load(ref,map_location='cpu',weights_only=True)
                result.update(first_grad_sha256=hashlib.sha256(g.numpy().tobytes()).hexdigest(),first_loss=loss,first_grad_norm=norm,grad_rel=float((g-z).norm()/z.norm()),grad_cos=float(F.cosine_similarity(g[None],z[None])),grad_exact=torch.equal(g,z))
        result.update(ok=True,seconds=ts,median=statistics.median(ts[3:]),peak_GiB=torch.cuda.max_memory_allocated()/2**30,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
    except torch.OutOfMemoryError:result.update(ok=False,error='CUDA OOM',peak_GiB=torch.cuda.max_memory_allocated()/2**30)
    write(path,result);print(result,flush=True)
@torch.no_grad()
def readout(net,rows,mode):
    pred=[];pr=[]
    for j in range(0,len(rows),160):
        g=rows[j:j+160];lengths=[len(r['prompt']) for r in g]
        ids=torch.tensor([r['prompt']+[0]*(max(lengths)-len(r['prompt'])) for r in g],device='cuda')
        z=net(ids,mode)[torch.arange(len(g)),torch.tensor(lengths)-1].float()
        pred.extend(z.argmax(1).cpu().tolist());pr.extend(z.softmax(-1)[torch.arange(len(g)),torch.tensor([r['target'] for r in g])].cpu().tolist())
    return pred,pr
@torch.no_grad()
def validate(net,data,mode):
    total=0.;count=0
    for start in range(0,len(data)-1,32768):
        x,y,n=batch(data,start);count+=n
        for a,b in zip(x.split(8),y.split(8)):total+=F.cross_entropy(net(a,mode).flatten(0,1),b.flatten(),reduction='sum').item()
    assert count==meta['val_tokens']
    return total/count
def train_arm(mode,count,cache,data):
    net,opt=setup();folder=out/mode;folder.mkdir(exist_ok=False)
    write(folder/'setup.json',dict(mode=mode,initial=hash_model(net),parameters=sum(v.numel() for v in net.parameters()),count=count,cache=cache,seed=meta['seed'],torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),input_hashes=meta['hashes']))
    probes=json.loads((root/'corpus/probes.json').read_text())
    main=[r for r in probes if r['pool']=='main'];events=defaultdict(list)
    for r in probes:
        if r['pool']=='cal':
            for lag in [0,meta['delay_steps']]:events[r['last']+lag,lag].append(r)
    val=np.memmap(root/'corpus/val.u16',dtype='<u2',mode='r')
    steps=meta['steps'];gates={round(steps*f) for f in (.875,.9375,1.)}
    with (folder/'steps.csv').open('x',buffering=1) as tr,(folder/'cal.csv').open('x',buffering=1) as cf,(folder/'main.csv').open('x',buffering=1) as mf,(folder/'validation.jsonl').open('x',buffering=1) as vf:
        log=csv.writer(tr);log.writerow(['step','loss','grad_norm','seconds'])
        cal=csv.writer(cf);cal.writerow(['person','a','k','step','lag','hit','p'])
        score=csv.writer(mf);score.writerow(['step','readout','person','a','k','hit','p'])
        for step in range(1,steps+1):
            t=time.monotonic();loss,norm=update(net,opt,data,step,mode,count,cache)
            if not np.isfinite(loss+norm):raise RuntimeError(f'nonfinite at {step}')
            log.writerow([step,loss,norm,time.monotonic()-t])
            for lag in (0,meta['delay_steps']):
                rows=events[step,lag]
                if rows:
                    pred,pr=readout(net,rows,'bf16')
                    for r,y,v in zip(rows,pred,pr):cal.writerow([r['person'],r['attribute'],r['k'],step,lag,int(y==r['target']),v])
            if step%100==0 or step in gates:
                for ev in (['bf16','nvfp4'] if mode=='nvfp4' and step==steps else ['bf16']):
                    print(json.dumps(dict(step=step,readout=ev,nll=validate(net,val,ev))),file=vf)
                    if step==steps or (mode=='bf16' and step%100==0):
                        pred,pr=readout(net,main,ev)
                        for r,y,v in zip(main,pred,pr):score.writerow([step,ev,r['person'],r['attribute'],r['k'],int(y==r['target']),v])
            if step%64==0 or step==steps:print(mode,step,loss,flush=True)
        write(folder/'done.json',dict(steps=step,tokens=meta['train_tokens'],cal_people=sum(meta["cal_people_per_bin"]),main_people=1800))
if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('task',choices=['train','bench']);arg.add_argument('mode',choices=['bf16','nvfp4']);arg.add_argument('micro',type=int,choices=[1,2,4,8]);arg.add_argument('--cache',action='store_true')
    opts=arg.parse_args();data=np.memmap(root/'corpus/train.u16',dtype='<u2',mode='r')
    assert len(data)==meta['train_tokens']+1
    if opts.task=='bench':bench(opts.mode,opts.micro,opts.cache,data)
    else:
        qc=root/'grad_qc.py'
        if opts.mode=='nvfp4' and qc.exists():
            import subprocess
            subprocess.run([sys.executable,'-Bu',str(qc)],check=True)
        train_arm(opts.mode,opts.micro,opts.cache,data)
