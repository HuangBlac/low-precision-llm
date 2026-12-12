# Run as a short-lived subprocess, independently of the training model and its RNG.
import sys,json,torch
sys.path.insert(0,'/content/rarefacts')
from train import encode
torch.manual_seed(174438191)
x=torch.randn(256,48)
x[0,:]=0;x[1,0]=96
levels=torch.tensor([0.,.5,1.,1.5,2.,3.,4.,6.])
ts=x.abs().max()/2688
rows=x.reshape(-1,16)
scale=(rows.abs().amax(1,keepdim=True)/(6*ts)).clamp_max(448).to(torch.float8_e4m3fn).float()*ts
absnorm=rows.abs()/scale.clamp_min(1e-30)
dist=(absnorm[:,:,None]-levels).abs()
idx=dist.argmin(2)
for even in [2,4,6]:
    idx=torch.where(dist[:,:,even]==dist.amin(2),even,idx)
ref=(levels[idx]*scale*rows.sign()).reshape_as(x)
actual=encode(x.cuda()).cpu()
torch.testing.assert_close(actual,ref,rtol=2e-6,atol=1e-7)
test=torch.tensor([0,.25,.5,.75,1,1.25,1.5,1.75,2,2.5,3,3.5,4,5,6,-6.]).repeat(4096,1)
err=(encode(test.cuda(),True).cpu().mean(0)-test[0]).abs().max().item()
assert err<.05
print(json.dumps(dict(elements=x.numel(),nearest_max_absolute_error=(ref-actual).abs().max().item(),stochastic_sample_rows=len(test),sr_max_mean_error=err)))
