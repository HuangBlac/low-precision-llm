"""FP32 accurate Turing fallback for machines without Triton/BF16 tensor cores."""
import torch
import model_reference as m
# E2M1/E4M3 FP32 simulation on the same axes as the Triton encoder.
def eager(x,sr=False):
    v=x.contiguous().reshape(-1,16)
    a=v.abs()
    ts=(a.amax()/2688.).clamp_min(1e-30)
    b=(a.amax(1,keepdim=True)/(6*ts)).clamp_max(448)
    e=torch.exp2((torch.log2(b.clamp_min(1e-30)).floor()-3).clamp_min(-9))
    scale=(torch.round(b/e)*e).clamp_max(448)*ts
    z=(a/scale.clamp_min(1e-30)).clamp_max(6)
    width=torch.where(z<2,.5,torch.where(z<4,1.,2.))
    code=z/width
    if sr:
        lo=code.floor()
        rounded=lo+(torch.rand_like(code)<code-lo)
    else:rounded=code.round()
    return (v.sign()*rounded*width*scale).reshape_as(x)
m.encode=eager
# The reference module uses the global symbol within Linear.forward/backward.
Model=m.Model
encode=eager
qrng=m.qrng
