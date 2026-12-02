import json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,'job')
import train as pilot
state=torch.load('weight-bits/fp16-evaluation.pt',map_location='cpu',mmap=True,weights_only=True)
assert state['branch']=='A' and state['step']==640
model=pilot.network.Model(32128,13,1664,13,4608)
model.load_state_dict(state['model'])
dev=torch.device('cuda')
model=model.to(dev).eval()
data=np.load('job/validation.npy',mmap_mode='r')
pilot.network.row_quant=lambda x,stochastic:x.half()
with torch.no_grad():
 losses=[pilot.loss_on(model,data,j*512,dev) for j in range(256)]
 actual=torch.stack(losses).mean().item()
expected=json.loads(Path('records/A/result.json').read_text())['evals'][-1]['fp16']
result=dict(seed=135725581,branch='A',step=640,mode='fp16',targets=256*512,evaluated_nll=actual,training_record_nll=expected,exact=(actual==expected),model_state='exact FP16 evaluation operands')
assert result['exact'],result
print(json.dumps(result))
