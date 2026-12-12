"""Witness an uninterrupted step 17, or reproduce it from the downloaded pair."""
import os
os.environ['FACTS40_SHORT_CHECK']='1'
import json,sys,hashlib,platform
from pathlib import Path
import numpy as np
import torch
import train_pair as t
from vault import digest
p=t.p
def hash_tensor(h,v):
    a=v.detach().cpu().contiguous().numpy()
    h.update(str((a.dtype,a.shape)).encode());h.update(a.tobytes())
def state(mode,step,loss,model,opt):
    groups={x:hashlib.sha256() for x in ('model','adam_m','adam_v','adam_step','cuda_rng')}
    for name,w in model.named_parameters():
        groups['model'].update(name.encode());hash_tensor(groups['model'],w)
        for key,group in (('exp_avg','adam_m'),('exp_avg_sq','adam_v'),('step','adam_step')):
            hash_tensor(groups[group],opt.state[w][key])
    hash_tensor(groups['cuda_rng'],torch.cuda.get_rng_state())
    return dict(step=step,loss=loss,**{k:h.hexdigest() for k,h in groups.items()},
                rounding_rng=t.impl.qrng.bit_generator.state)
def save_live(mode,step,loss,net,opt):
    if step==16:
        # Save without reinitializing either model or optimizer. The worker then
        # really performs the next update in memory.
        torch.save(dict(step=step,model=net.state_dict(),opt=opt.state_dict(),rng=torch.cuda.get_rng_state(),
                        numpy=t.impl.qrng.bit_generator.state),p/f'live-{mode}.pt')
    if step==17:expected[mode]=state(mode,step,loss,net,opt)
def check(mode,step,loss,net,opt):
    assert step==17
    actual[mode]=state(mode,step,loss,net,opt)
expected={};actual={}
def machine():
    return dict(boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))
if sys.argv[1]=='source':
    from vault import post_pair
    for m in ['bf16','nvfp4']:
        t.segment(m,17,save_live)
        # Make the archival logs describe the checkpoint rather than the reference-only step.
        d=t.out/m/'00017';z=t.out/m/'00016'
        lines=(d/'steps.csv').read_text().splitlines(keepends=True)
        assert len(lines)==18
        (d/'steps.csv').write_text(''.join(lines[:-1]));(d/'done').write_text('16')
        d.rename(z);(p/f'live-{m}.pt').replace(t.ck/f'{m}.pt')
    (t.out/'progress.json').write_text(json.dumps(dict(step=16,modes=['bf16','nvfp4'])))
    (p/'reference.json').write_text(json.dumps(dict(machine=machine(),expected=expected),indent=2))
    post_pair(p,16,'/dev/shm/facts40-ticket')
elif sys.argv[1]=='restored':
    expected=json.loads((p/'reference.json').read_text())
    assert machine()['boot']!=expected['machine']['boot']
    for m in ['bf16','nvfp4']:t.segment(m,17,check)
    different={m:[k for k in actual[m] if actual[m][k]!=expected['expected'][m][k]] for m in actual}
    result=dict(machine=machine(),actual=actual,mismatches=different,passed=not any(different.values()))
    (p/'acceptance.json').write_text(json.dumps(result,indent=2))
    assert result['passed'],different
else:raise ValueError(sys.argv[1])
