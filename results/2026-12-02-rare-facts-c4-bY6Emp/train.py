"""C4 paired precision experiment. Run once per model on a dedicated CUDA GPU."""
from pathlib import Path
import argparse,csv,hashlib,json,math,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

@triton.jit
def encode_kernel(X,Y,A,N:tl.constexpr,SEED,STOCH:tl.constexpr):
    ix=tl.program_id(0)*256+tl.arange(0,256)
    v=tl.load(X+ix,ix<N,0.)
    ts=tl.maximum(tl.load(A)/2688.,1.e-30)
    b=tl.minimum(tl.max(tl.reshape(tl.abs(v),(16,16)),1)/(6.*ts),448.)
    e=tl.exp2(tl.maximum(-9.,tl.floor(tl.log2(tl.maximum(b,1.e-30)))-3.))
    # round ties to even via libdevice.
    scale=tl.minimum(448.,libdevice.rint(b/e)*e)*ts
    scale=tl.reshape(tl.broadcast_to(scale[:,None],(16,16)),(256,))
    z=tl.minimum(6.,tl.abs(v)/tl.maximum(scale,1.e-30))
    inc=tl.where(z<2.,0.5,tl.where(z<4.,1.,2.))
    value=z/inc
    if STOCH:
        lower=tl.floor(value)
        code=lower+(tl.rand(SEED,ix)<value-lower).to(tl.float32)
    else:
        code=libdevice.rint(value)
    tl.store(Y+ix,tl.where(v<0,-1.,1.)*code*inc*scale,ix<N)

qrng=np.random.default_rng(174438191)
def encode(x,sr=False):
    x=x.contiguous()
    assert x.size(-1)%16==0
    y=torch.empty_like(x)
    encode_kernel[(triton.cdiv(x.numel(),256),)](x,y,x.detach().abs().amax(),x.numel(),int(qrng.integers(2**31)) if sr else 0,sr)
    return y

def bf(x): return x.bfloat16().float()
def rotate(x,signs,h): return ((x.reshape(-1,16)*signs)@h).reshape_as(x)

class Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,mode,h):
        ctx.save_for_backward(x,w,h);ctx.mode=mode
        q=encode if mode=='nvfp4' else bf
        return q(x)@q(w).T
    @staticmethod
    def backward(ctx,g):
        x,w,h=ctx.saved_tensors
        dy=g.reshape(-1,w.size(0));xt=x.reshape(-1,w.size(1)).T
        if ctx.mode=='nvfp4':
            dx=encode(dy,True)@encode(w.T,True).T
            signs=torch.randint(2,(16,),device=x.device).float()*2-1
            dw=encode(rotate(dy.T,signs,h),True)@encode(rotate(xt,signs,h),True).T
        else:
            dy=bf(dy);dx=dy@bf(w);dw=dy.T@bf(xt).T
        return dx.reshape_as(x),dw,None,None

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv=nn.Linear(256,768,bias=False);self.proj=nn.Linear(256,256,bias=False)
        self.up=nn.Linear(256,1408,bias=False);self.down=nn.Linear(704,256,bias=False)
        self.n1=nn.RMSNorm(256,eps=1e-5);self.n2=nn.RMSNorm(256,eps=1e-5)
    def forward(self,x,mode,h,c,s):
        def l(x,layer):return Linear.apply(x,layer.weight,mode,h)
        q,k,v=l(self.n1(x),self.qkv).view(x.size(0),x.size(1),3,4,64).permute(2,0,3,1,4).unbind()
        def rot(t):
            a,b=t.chunk(2,-1);return torch.cat((a*c-b*s,a*s+b*c),-1)
        z=F.scaled_dot_product_attention(rot(q),rot(k),v,is_causal=True)
        x=x+l(z.transpose(1,2).reshape_as(x),self.proj)
        a,b=l(self.n2(x),self.up).chunk(2,-1)
        return x+l(F.silu(a)*b,self.down)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(32000,256);self.blocks=nn.ModuleList(Block() for _ in range(6))
        self.norm=nn.RMSNorm(256,eps=1e-5)
        h=torch.ones(1,1)
        for _ in range(4):h=torch.kron(h,torch.tensor([[1.,1.],[1.,-1.]]))
        self.register_buffer('had',h/4)
        angles=torch.arange(256)[:,None]*10000**(-torch.arange(0,64,2)/64.)
        self.register_buffer('co',angles.cos());self.register_buffer('si',angles.sin())
        for p in self.parameters():
            if p.ndim==2:nn.init.normal_(p,std=.02)
    def forward(self,ids,mode):
        x=self.emb(ids)
        for block in self.blocks:
            x=block(x,mode,self.had,self.co[:ids.size(1)],self.si[:ids.size(1)])
        return F.linear(self.norm(x),self.emb.weight)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['bf16','nvfp4'])
    parser.add_argument('--bench',action='store_true')
    args=parser.parse_args()
    mode=args.mode;torch.manual_seed(174438191)
    torch.backends.cuda.matmul.allow_tf32=False
    root=Path(__file__).resolve().parent
    out=root/'output';out.mkdir(exist_ok=True)
    tokens=np.load(root/'corpus/mixed.npy',mmap_mode='r')
    val=np.load(root/'corpus/validation.npy',mmap_mode='r')
    facts=json.loads((root/'corpus/facts.json').read_text())
    def batch(raw,step):
        seq=raw[(step-1)*16384:step*16384+1].astype('int64')
        ids=torch.from_numpy(seq).cuda()
        return ids[:-1].reshape(64,256),ids[1:].reshape(64,256)
    model=Model()
    digest=hashlib.sha256()
    for p in model.parameters():digest.update(p.detach().numpy().tobytes())
    identity=dict(init_sha256=digest.hexdigest(),parameters=sum(p.numel() for p in model.parameters()),
                  gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))
    print(identity,flush=True)
    model.cuda()
    opt=torch.optim.AdamW([{'params':[p for p in model.parameters() if p.ndim==2],'weight_decay':0.1},
                           {'params':[p for p in model.parameters() if p.ndim==1],'weight_decay':0.}],
                          lr=.001,betas=(.9,.95),fused=True)
    label=mode+('-bench' if args.bench else '')
    (out/(label+'-setup.json')).write_text(json.dumps(identity))
    @torch.no_grad()
    def probes(step,stage,writer):
        selected=[(i,f) for i,f in enumerate(facts) if f['last']+(32 if stage=='delay' else 0)==step]
        for begin in range(0,len(selected),32):
            group=selected[begin:begin+32];lens=[len(f['prompt']) for _,f in group]
            ids=torch.tensor([f['prompt']+[0]*(max(lens)-len(f['prompt'])) for _,f in group],device='cuda')
            scores=model(ids,'bf16')[torch.arange(len(group)),torch.tensor(lens)-1].float().cpu()
            pr=scores.softmax(-1)
            for j,(i,f) in enumerate(group):writer.writerow([i,f['pool'],f['exposures'],stage,step,int(scores[j].argmax()),f['target'],pr[j,f['target']].item()])
    with (out/(label+'-facts.csv')).open('x',buffering=1) as fo,(out/(label+'-steps.csv')).open('x',buffering=1) as tr:
        fw=csv.writer(fo);fw.writerow(['id','pool','k','stage','step','prediction','target','probability'])
        tw=csv.writer(tr);tw.writerow(['step','loss','seconds'])
        for step in range(1,13 if args.bench else 2049):
            start=time.monotonic();x,y=batch(tokens,step)
            opt.zero_grad(set_to_none=True)
            for g in opt.param_groups:g['lr']=.001*min(1.,step/41.,(2048-step)/410.)
            nll=0.
            for a,b in zip(x.split(8),y.split(8)):
                loss=F.cross_entropy(model(a,mode).flatten(0,1),b.flatten())/8
                loss.backward();nll+=loss.detach()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            torch.cuda.synchronize()
            lossval=nll.item()
            if not math.isfinite(lossval):raise RuntimeError('nonfinite loss')
            tw.writerow([step,lossval,time.monotonic()-start])
            if step%64==0 or step==1:print(mode,step,lossval,flush=True)
            if args.bench:continue
            if step in (1792,1920,2048):
                with torch.no_grad():
                    total=0.
                    for k in range(1,17):
                        a,b=batch(val,k)
                        for xx,yy in zip(a.split(8),b.split(8)):
                            total+=F.cross_entropy(model(xx,'bf16').flatten(0,1),yy.flatten(),reduction='sum').item()
                    with (out/(mode+'-val.jsonl')).open('a') as fp:
                        print(json.dumps(dict(step=step,nll=total/262144)),file=fp)
            if step>=1568 and (step-1568)%32==0:
                probes(step,'immediate',fw);probes(step,'delay',fw)
if __name__=='__main__':main()
