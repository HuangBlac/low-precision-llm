"""Paired training in resumable 512-step segments. Output belongs to a single frozen configuration."""
import csv,hashlib,json,os,sys,time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import model as impl
p=Path(__file__).resolve().parent
cfg=json.loads((p/'config.json').read_text());steps=cfg['steps'];seed=174438191
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
# Acceptance reads only the exact frozen first 17 batches. The original full
# learning-rate schedule and total training length remain in config.json.
short=os.environ.get('FACTS40_SHORT_CHECK')=='1'
mixed=np.memmap(p/('corpus/first17.u16' if short else 'corpus/mixed.u16'),dtype='<u2',mode='r')
val=None if short else np.memmap(p/'corpus/validation.u16',dtype='<u2',mode='r')
facts=json.loads((p/'corpus/facts.json').read_text())
assert len(mixed)==(17 if short else steps)*32768+1
assert short or len(val)==524289
out=p/'output';out.mkdir(exist_ok=True)
ck=p/'ckpt';ck.mkdir(exist_ok=True)
lasts=set(f['last'] for f in facts)
def batch(src,step):
    x=torch.from_numpy(src[(step-1)*32768:step*32768+1].astype(np.int64)).cuda()
    return x[:-1].view(64,512),x[1:].view(64,512)

@torch.no_grad()
def probe(net,step,stage,w):
    rows=[f for f in facts if f['last']+(16 if stage=='delay' else 0)==step]
    for start in range(0,len(rows),32):
        g=rows[start:start+32];lengths=[len(f['prompt']) for f in g]
        ids=torch.tensor([f['prompt']+[0]*(max(lengths)-len(f['prompt'])) for f in g],device='cuda')
        logits=net(ids,'bf16')[torch.arange(len(g)),torch.tensor(lengths)-1].cpu()
        pred=logits.argmax(1).tolist();probs=logits.softmax(1)
        for i,f in enumerate(g):
            w.writerow([f['id'],f['pool'],f['k'],stage,step,pred[i],f['target'],float(probs[i,f['target']])])

@torch.no_grad()
def validation(net):
    total=0.
    for i in range(1,17):
        x,y=batch(val,i)
        for a,b in zip(x.split(8),y.split(8)):
            total+=F.cross_entropy(net(a,'bf16').flatten(0,1),b.flatten(),reduction='sum').item()
    return total/(len(val)-1)

def segment(mode,stop,observe=None):
    if short and stop>17:raise ValueError("Short acceptance is capped at 17 steps")
    torch.manual_seed(seed)
    impl.qrng=np.random.default_rng(seed)
    net=impl.Model()
    outdir=out/mode;outdir.mkdir(exist_ok=True)
    setup=outdir/'setup.json'
    if not setup.exists():
        h=hashlib.sha256()
        for param in net.parameters():h.update(param.detach().numpy().tobytes())
        setup.write_text(json.dumps(dict(init_sha256=h.hexdigest(),parameters=sum(v.numel() for v in net.parameters()),gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),config=cfg)))
    net.cuda()
    opt=torch.optim.AdamW([dict(params=[v for v in net.parameters() if v.ndim==2],weight_decay=.1),
                           dict(params=[v for v in net.parameters() if v.ndim==1],weight_decay=0.)],lr=.001,betas=(.9,.95),fused=True)
    prev=0; path=ck/f'{mode}.pt'
    if path.exists():
        state=torch.load(path,map_location='cpu',weights_only=False)
        prev=state['step'];net.load_state_dict(state['model']);opt.load_state_dict(state['opt'])
        torch.cuda.set_rng_state(state['rng']);impl.qrng.bit_generator.state=state['numpy']
        del state
    if prev==stop:
        (outdir/f'{stop:05d}'/'done').write_text(str(stop))
        return
    if prev>stop:raise RuntimeError("Checkpoint ahead of missing segment records")
    d=outdir/f'{stop:05d}';d.mkdir(exist_ok=True)
    with (d/'steps.csv').open('w',buffering=1) as trace,(d/'facts.csv').open('w',buffering=1) as measurements,(d/'val.jsonl').open('w',buffering=1) as vf:
        log=csv.writer(trace);log.writerow(['step','nll','seconds'])
        fw=csv.writer(measurements);fw.writerow(['id','pool','k','stage','step','prediction','target','probability'])
        for step in range(prev+1,stop+1):
            t=time.monotonic()
            x,y=batch(mixed,step)
            for g in opt.param_groups:g['lr']=.001*min(1.,step/max(1,round(steps*.02)),(steps-step)/round(steps*.2))
            opt.zero_grad(set_to_none=True);nll=0.
            for a,b in zip(x.split(8),y.split(8)):
                loss=F.cross_entropy(net(a,mode).flatten(0,1),b.flatten())/8
                loss.backward();nll+=loss.detach()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step();num=nll.item()
            if not np.isfinite(num):raise ValueError(f'{mode} step {step} nonfinite')
            log.writerow([step,num,time.monotonic()-t])
            if observe is not None:observe(mode,step,num,net,opt)
            if step in cfg['validation_steps']:
                print(json.dumps(dict(step=step,nll=validation(net))),file=vf)
            if step in lasts:probe(net,step,'immediate',fw)
            if step-16 in lasts:probe(net,step,'delay',fw)
            if step%64==0 or step==stop:
                (out/'progress.json').write_text(json.dumps(dict(mode=mode,step=step,total=steps,nll=num,time=time.time())))
    tmp=path.with_suffix('.tmp')
    torch.save(dict(step=stop,model=net.state_dict(),opt=opt.state_dict(),rng=torch.cuda.get_rng_state(),
                    numpy=impl.qrng.bit_generator.state),tmp)
    os.replace(tmp,path)
    (d/'done').write_text(str(stop))
    print(mode,stop,flush=True)

if __name__=='__main__':
    raise SystemExit('Select the acceptance entry point explicitly; no long run is authorized.')
