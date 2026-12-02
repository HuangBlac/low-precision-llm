"""Store or restore the V100 reference's exact FP16 validation projection operands."""
from pathlib import Path
import hashlib,json,sys,zipfile,os
import torch
import numpy as np
torch.set_num_threads(1)
mode=sys.argv[1]; ev=torch.load(sys.argv[2],mmap=True,weights_only=True,map_location='cpu')
assert ev['step']==640 and ev['branch']=='A'
def halfbits(x):return x.half().contiguous().numpy().view('<u2')
def sha(a):return hashlib.sha256(a.tobytes()).hexdigest()
if mode=='pack':
    true=torch.load(sys.argv[3],mmap=True,weights_only=True,map_location='cpu')
    assert true['step']==640 and true['signature']==ev['signature']
    path=Path(sys.argv[4]); temp=path.with_suffix('.tmp'); meta={}
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for k,(code,sc) in ev['projection_codes'].items():
            base=halfbits(code.view(torch.float8_e4m3fn).float()*sc)
            dest=halfbits(true['model'][k+'.weight'])
            delta=dest-base
            z.writestr(k+'.low',(delta&255).astype('u1').tobytes())
            z.writestr(k+'.high',(delta>>8).astype('u1').tobytes())
            meta[k]=sha(dest)
        z.writestr('projection-sha256.json',json.dumps(meta))
    os.replace(temp,path)
else:
    recovered=ev['model'].copy()
    with zipfile.ZipFile(sys.argv[3]) as z:
        m=json.loads(z.read('projection-sha256.json'))
        for k,(code,sc) in ev['projection_codes'].items():
            base=halfbits(code.view(torch.float8_e4m3fn).float()*sc)
            lo=np.frombuffer(z.read(k+'.low'),dtype='u1').astype('<u2')
            hi=np.frombuffer(z.read(k+'.high'),dtype='u1').astype('<u2')
            a=base+(lo+(hi<<8)).reshape(base.shape)
            assert sha(a)==m[k],k
            recovered[k+'.weight']=torch.from_numpy(a.view('<f2'))
    torch.save(dict(model=recovered,format='V100 FP16 evaluation weights',seed=ev['seed'],step=640,branch='A',signature=ev['signature']),sys.argv[4])
