import torch, numpy as np,json
import model as fast, model_reference as ref
torch.manual_seed(174438191)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
w=torch.randn(704,512,device='cuda')
x=torch.randn(2,512,512,device='cuda')
g=torch.randn(2,512,704,device='cuda')
h=torch.tensor([[1.]],device='cuda')
for _ in range(4):h=torch.kron(torch.tensor([[1.,1.],[1.,-1.]],device='cuda'),h)
h=h/4
for mode in ['bf16','nvfp4']:
 o=[]
 for mod in [ref,fast]:
    torch.cuda.manual_seed(174438191);mod.qrng=np.random.default_rng(174438191)
    xx=x.detach().requires_grad_();ww=w.detach().requires_grad_()
    y=mod.Linear.apply(xx,ww,mode,h)
    dx,dw=torch.autograd.grad(y,(xx,ww),grad_outputs=g)
    o.append([z.detach() for z in (y,dx,dw)])
 err=[((a-b).norm()/a.norm()).item() for a,b in zip(*o)]
 print(json.dumps(dict(mode=mode,relative_errors_forward_dx_dw=err)),flush=True)
 assert max(err)<3e-5
