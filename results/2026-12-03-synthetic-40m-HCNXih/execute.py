"""Isolate OOM candidates, then lock microbatch count using timings only."""
import subprocess as sp,sys,json
from pathlib import Path
p=Path(__file__).resolve().parent;out=p/'output';out.mkdir(exist_ok=True)
def run(args):sp.run([sys.executable,'-Bu',str(p/'run.py'),*args],check=True)
def datum(mode,n,c):return json.loads((out/f'bench-{mode}-{n}-{c}.json').read_text())
for n in [8,2,1]:
    for mode in ['bf16','nvfp4']:
        run(['bench',mode,str(n)])
    if datum('nvfp4',n,0)['ok'] and n>1:
        run(['bench','nvfp4',str(n),'--cache'])
choices=[]
for n in [8,2,1]:
    b=datum('bf16',n,0);v=datum('nvfp4',n,0)
    if not(b['ok'] and v['ok']):continue
    if b['grad_rel']>.001 or v['grad_cos']<.90:continue
    flags=False
    if n>1:
        c=datum('nvfp4',n,1)
        if c['ok'] and c['median']<v['median']*.98 and c['first_loss']==v['first_loss'] and c['first_grad_sha256']==v['first_grad_sha256']:
            v=c;flags=True
    choices.append((b['median']+v['median'],n,flags))
best=min(x[0] for x in choices)
# Within timing noise favor the fewer microbatches used by the paper.
wall,n,cache=min((x for x in choices if x[0]<=best*1.03),key=lambda x:x[1])
(out/'selected.json').write_text(json.dumps(dict(microbatches=n,forward_cache=cache,paired_step_seconds=wall,choices=choices)))
print('selected',n,cache,wall,flush=True)
for mode in ['bf16','nvfp4']:
    run(['train',mode,str(n)]+(['--cache'] if mode=='nvfp4' and cache else []))
(out/'complete').write_text('pair complete')
