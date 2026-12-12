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
def encode_kernel(X,Y,A,N:tl.constexpr,SEED,STOCH:tl.constexpr,RAW:tl.constexpr):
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
    unit=scale/ts if RAW else scale
    tl.store(Y+ix,tl.where(v<0,-1.,1.)*code*inc*unit,ix<N)

qrng=np.random.default_rng(174438191)
def encode(x,sr=False,raw=False):
    x=x.contiguous()
    assert x.size(-1)%16==0
    y=torch.empty_like(x,dtype=torch.bfloat16 if raw else x.dtype)
    amax=x.detach().abs().amax()
    encode_kernel[(triton.cdiv(x.numel(),256),)](x,y,amax,x.numel(),int(qrng.integers(2**31)) if sr else 0,sr,raw)
    return (y,(amax/2688.).clamp_min(1e-30)) if raw else y

def bf(x): return x.bfloat16().float()
def rotate(x,signs,h): return ((x.reshape(-1,16)*signs)@h).reshape_as(x)

forward_weight_cache=None

def multiply(a,b,fp4,sr=False,cache_weight=False):
    """Rows of a times rows of b. Internal block codes fit exactly into BF16."""
    shape=(*a.shape[:-1],b.shape[0])
    a=a.reshape(-1,a.shape[-1])
    if fp4:
        a,sa=encode(a,sr,True)
        if cache_weight and forward_weight_cache is not None:
            assert not sr
            key=(b.data_ptr(),b._version)
            if key not in forward_weight_cache:
                forward_weight_cache[key]=encode(b,False,True)
            b,sb=forward_weight_cache[key]
        else:
            b,sb=encode(b,sr,True)
    else:
        a=a.bfloat16();b=b.bfloat16()
    result=torch.mm(a,b.T,out_dtype=torch.float32).view(shape)
    return result*(sa*sb) if fp4 else result

class Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,mode,h):
        ctx.save_for_backward(x,w,h);ctx.fp4=(mode=='nvfp4')
        return multiply(x,w,ctx.fp4,cache_weight=True)
    @staticmethod
    def backward(ctx,g):
        x,w,h=ctx.saved_tensors
        dy=g.reshape(-1,w.size(0));xt=x.reshape(-1,w.size(1)).T
        dx=multiply(dy,w.T,ctx.fp4,True)
        a=dy.T
        if ctx.fp4:
            signs=torch.randint(2,(16,),device=x.device).float()*2-1
            a=rotate(a,signs,h);xt=rotate(xt,signs,h)
        dw=multiply(a,xt,ctx.fp4,True)
        return dx.reshape_as(x),dw,None,None

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv=nn.Linear(512,1536,bias=False);self.proj=nn.Linear(512,512,bias=False)
        self.up=nn.Linear(512,2816,bias=False);self.down=nn.Linear(1408,512,bias=False)
        self.n1=nn.RMSNorm(512,eps=1e-5);self.n2=nn.RMSNorm(512,eps=1e-5)
    def forward(self,x,mode,h,c,s):
        def l(x,layer):return Linear.apply(x,layer.weight,mode,h)
        q,k,v=l(self.n1(x),self.qkv).view(x.size(0),x.size(1),3,8,64).permute(2,0,3,1,4).unbind()
        def rot(t):
            a,b=t.chunk(2,-1);return torch.cat((a*c-b*s,a*s+b*c),-1)
        z=F.scaled_dot_product_attention(rot(q),rot(k),v,is_causal=True)
        x=x+l(z.transpose(1,2).reshape_as(x),self.proj)
        a,b=l(self.n2(x),self.up).chunk(2,-1)
        return x+l(F.silu(a)*b,self.down)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(2944,512);self.blocks=nn.ModuleList(Block() for _ in range(8))
        self.head=nn.Linear(512,2944,bias=False)
        self.norm=nn.RMSNorm(512,eps=1e-5)
        h=torch.ones(1,1)
        for _ in range(4):h=torch.kron(h,torch.tensor([[1.,1.],[1.,-1.]]))
        self.register_buffer('had',h/4)
        angles=torch.arange(512)[:,None]*10000**(-torch.arange(0,64,2)/64.)
        self.register_buffer('co',angles.cos());self.register_buffer('si',angles.sin())
        for p in self.parameters():
            if p.ndim==2:nn.init.normal_(p,std=.02)
    def forward(self,ids,mode):
        x=self.emb(ids)
        for block in self.blocks:
            x=block(x,mode,self.had,self.co[:ids.size(1)],self.si[:ids.size(1)])
        return self.head(self.norm(x))

