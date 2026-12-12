"""Paired, synthetic rare-fact MPS pilot. Run with a fresh output directory."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from precision import Projection, SEEDS, bf, q4

SEED = 174438191
BINS = (1, 2, 4, 8, 16)
N = 32
BATCH = 64
LAST = 161
DELAY = 24
STEPS = LAST + 4 + DELAY
VOCAB = 2944
WIDTH = 512
FF = 1408
# Prompts (all are seven next-token targets per eight-token document).
# 0=BOS, 1=EOS, 2=record, 3=profile, 4=census, 5=lists, 6=gives,
# 7=notes, 8=city, 9=is, 10=as; person IDs start at 32; values at 2800.
TEMPLATES = [(2,5,9), (3,6,10), (4,7,9)]
def digest(data):
    return hashlib.sha256(data).hexdigest()

def make_data():
    rng = np.random.default_rng(SEED)
    k = len(BINS)*N
    values = np.concatenate([rng.permutation(np.arange(N)%16) for _ in BINS])
    background = rng.integers(16, size=512)
    end = np.tile(np.arange(5), k//5)
    rng.shuffle(end)
    end += LAST
    slots = [[] for _ in range(STEPS+1)]
    for i, count in enumerate(np.repeat(BINS, N)):
        earlier = rng.choice(np.arange(25,LAST), size=count-1, replace=False)
        for step in [*earlier, end[i]]:
            slots[step].append(i)
    def row(person, value, template):
        first, verb, prep = TEMPLATES[template]
        return [0,first,32+person,verb,8,prep,2800+value,1]
    def bg():
        person=int(rng.integers(512))
        return row(k+person,background[person],int(rng.integers(3)))
    batches=[]
    for ids in slots[1:]:
        assert len(ids) <= BATCH
        records=[row(i, values[i], int(rng.integers(2))) for i in ids]
        records.extend(bg() for _ in range(BATCH-len(ids)))
        rng.shuffle(records)
        batches.append(records)
    stream=np.asarray(batches,dtype=np.int32)
    probes=np.asarray([row(i,v,2) for i,v in enumerate(values)],dtype=np.int32)
    val=np.asarray([bg() for _ in range(512)],dtype=np.int32)
    # Same entities and answers; recombine familiar prefix and verb/preposition.
    # Each resulting sentence form is held out for all persons.
    val[:,1] = 2 + ((val[:,1] - 2 + 1) % 3)
    seen = set(map(tuple, stream.reshape(-1, 8)))
    assert all(tuple(row) not in seen for row in val)
    for i in range(k):
        steps, _ = np.where(stream[:,:,2]==32+i)
        assert len(steps)==BINS[i//N] and steps[-1]+1==end[i]
        assert not np.any(stream[steps,:,1][stream[steps,:,2]==32+i]==4)
    return stream,probes,val,end

def matrix_hash(model):
    h=hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv=nn.Linear(WIDTH,3*WIDTH,bias=False)
        self.out=nn.Linear(WIDTH,WIDTH,bias=False)
        self.up=nn.Linear(WIDTH,2*FF,bias=False)
        self.down=nn.Linear(FF,WIDTH,bias=False)
        self.n1=nn.RMSNorm(WIDTH,eps=1e-5)
        self.n2=nn.RMSNorm(WIDTH,eps=1e-5)
    def forward(self,x,mode,had,cos,sin):
        def linear(v,layer):
            return Projection.apply(v,layer.weight,mode,had)
        q,k,v=linear(self.n1(x),self.qkv).view(x.shape[0],x.shape[1],3,8,64).permute(2,0,3,1,4).unbind()
        def rope(a):
            l,r=a.chunk(2,dim=-1)
            return torch.cat((l*cos-r*sin,l*sin+r*cos),dim=-1)
        z=F.scaled_dot_product_attention(rope(q),rope(k),v,is_causal=True)
        x=x+linear(z.transpose(1,2).reshape_as(x),self.out)
        a,b=linear(self.n2(x),self.up).chunk(2,-1)
        return x+linear(F.silu(a)*b,self.down)

class StableEmbedding(torch.autograd.Function):
    """Equivalent FP32 sum by token; avoid MPS atomic embedding backward."""
    @staticmethod
    def forward(ctx, ids, weight):
        ctx.save_for_backward(ids)
        ctx.vocab = weight.size(0)
        return F.embedding(ids, weight)

    @staticmethod
    def backward(ctx, gradients):
        ids, = ctx.saved_tensors
        membership = (ids.reshape(-1, 1) == torch.arange(ctx.vocab, device=ids.device)).float()
        return None, membership.T @ gradients.reshape(ids.numel(), -1)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(VOCAB,WIDTH)
        self.blocks=nn.ModuleList([Block() for _ in range(8)])
        self.norm=nn.RMSNorm(WIDTH,eps=1e-5)
        self.head=nn.Linear(WIDTH,VOCAB,bias=False)
        h=torch.ones(1,1)
        for _ in range(4):
            h=torch.cat([torch.cat([h,h],1),torch.cat([h,-h],1)],0)
        self.register_buffer('had',h/4)
        for p in self.parameters():
            if p.ndim==2: nn.init.normal_(p,std=0.02)
    def forward(self,ids,mode):
        x=StableEmbedding.apply(ids,self.emb.weight)
        angles=torch.arange(ids.size(1),device=x.device)[:,None]*10000**(-torch.arange(0,64,2,device=x.device)/64)
        cos,sin=angles.cos(),angles.sin()
        for block in self.blocks: x=block(x,mode,self.had,cos,sin)
        return self.head(self.norm(x))

def put(a):
    return torch.from_numpy(a.astype(np.int64)).to('mps')

@torch.no_grad()
def measure(model,probes,indices):
    rows=probes[indices]
    logits=model(put(rows[:,:6]),'bf16')[:,-1].cpu()
    probs=logits.softmax(-1)
    ans=torch.from_numpy(rows[:,6].astype(np.int64))
    return zip(indices,logits.argmax(-1).tolist(),probs.gather(1,ans[:,None]).flatten().tolist())

def run(out,mode,stream,probes,val,end):
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    SEEDS.seed(SEED)
    model=Model()
    initial=matrix_hash(model)
    model=model.to('mps')
    params=list(model.parameters())
    opt=torch.optim.AdamW([{'params':[p for p in params if p.ndim==2],'weight_decay':0.1},
                           {'params':[p for p in params if p.ndim==1],'weight_decay':0.0}],
                          lr=1e-3,betas=(.9,.95),foreach=False)
    started=time.monotonic()
    print(mode,'initial',initial,flush=True)
    with (out/f'{mode}-facts.csv').open('x') as f,(out/f'{mode}-steps.csv').open('x') as log:
        writer=csv.writer(f); writer.writerow(['stage','step','person','exposures','last_step','target','prediction','p_correct'])
        history=csv.writer(log); history.writerow(['step','lr','loss','seconds'])
        def probe(stage,step,ids):
            for i,pred,prob in measure(model,probes,ids):
                writer.writerow([stage,step,i,BINS[i//N],end[i],probes[i,6],pred,prob])
            f.flush()
        for ids in np.array_split(np.arange(len(end)),5): probe('before',0,ids)
        for step,rows in enumerate(stream,1):
            ids=put(rows)
            lr=1e-3*min(1,step/4,(STEPS-step)/(STEPS*.2))
            for g in opt.param_groups: g['lr']=lr
            opt.zero_grad(set_to_none=True)
            logits=model(ids[:,:-1],mode)
            loss=F.cross_entropy(logits.flatten(0,1),ids[:,1:].flatten())
            loss.backward()
            nn.utils.clip_grad_norm_(params,1.)
            opt.step()
            number=loss.item()
            if not math.isfinite(number): raise ValueError(f'nonfinite loss at {step}')
            history.writerow([step,lr,number,time.monotonic()-started])
            if step==1 or step%10==0:
                log.flush()
                print(mode,step,round(number,4),round(time.monotonic()-started,1),flush=True)
            for tag,offset in [('immediate',0),('delayed',DELAY)]:
                selected=np.flatnonzero(end+offset==step)
                if len(selected): probe(tag,step,selected)
        with torch.no_grad():
            losses=[]
            for rows in np.array_split(val,8):
                ids=put(rows)
                scores=model(ids[:,:-1],'bf16')
                losses.append(F.cross_entropy(scores.flatten(0,1),ids[:,1:].flatten()).item())
        assert all(p.dtype==torch.float32 and opt.state[p]['exp_avg'].dtype==torch.float32 and opt.state[p]['exp_avg_sq'].dtype==torch.float32 for p in params)
        result=dict(mode=mode,seed=SEED,initial_sha256=initial,parameters=sum(p.numel() for p in params),
                    validation_nll=float(np.mean(losses)),elapsed_seconds=time.monotonic()-started,
                    consumed_target_tokens=int(stream.size//8*7),steps=step)
        (out/f'{mode}.json').write_text(json.dumps(result,indent=2))
        print(result,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('directory',type=Path)
    ap.add_argument('--mode',choices=['bf16','nvfp4'],required=True)
    args=ap.parse_args()
    out=args.directory
    stream,probes,val,end=make_data()
    protocol=dict(seed=SEED,bins=BINS,low_bins=[1,2,4],persons_per_bin=N,delay_updates=DELAY,
        steps=STEPS,batch=BATCH,sequence_input=7,device='mps',torch=str(torch.__version__),os=platform.platform(),
        deterministic=True,init='CPU manual seed, normal std .02',stream_sha256=digest(stream.tobytes()),probe_sha256=digest(probes.tobytes()),
        validation_sha256=digest(val.tobytes()),mean_loss_close_relative=0.01,
        exposure_target_recall=0.5,comparison='full vocabulary top-1; increasing adjacent bins bracketing target, log2 exposure interpolation; ambiguous or absent crossing omitted')
    path=out/'protocol.json'
    if path.exists(): assert json.loads(path.read_text())==json.loads(json.dumps(protocol))
    else:
        with path.open('x') as f: json.dump(protocol,f,indent=2)
        np.savez_compressed(out/'paired-inputs.npz',tokens=stream,probes=probes,validation=val,last=end)
    run(out,args.mode,stream,probes,val,end)
