"""Join the segment records, verify counts and apply the previous decision rules."""
from pathlib import Path
import sys,json,csv
import numpy as np
p=Path(__file__).resolve().parent
root=p/'output'
cfg=json.loads((p/'config.json').read_text())
manifest=json.loads((p/'mixed-manifest.json').read_text())
facts=json.loads((p/'corpus/facts.json').read_text())
bins=np.array([1,2,4,8,16,32,64,128,256])
models=['bf16','nvfp4'];scores=[];cal_ok=True;out={}
def readcsv(f):
    with f.open() as h:return list(csv.DictReader(h))
for mode in models:
    folder=root/mode
    setup=json.loads((folder/'setup.json').read_text())
    segments=sorted(x for x in folder.iterdir() if x.is_dir() and (x/'done').exists())
    trace=[r for x in segments for r in readcsv(x/'steps.csv')]
    assert [int(r['step']) for r in trace]==list(range(1,cfg['steps']+1))
    assert np.isfinite([float(r['nll']) for r in trace]).all()
    vals={r['step']:r['nll'] for x in segments for r in map(json.loads,(x/'val.jsonl').read_text().splitlines())}
    assert sorted(vals)==cfg['validation_steps']
    rec=[r for x in segments for r in readcsv(x/'facts.csv')]
    assert len(rec)==2*len(facts)
    S={}
    for r in rec:
        i=int(r['id']);f=facts[i]
        assert r['pool']==f['pool'] and int(r['k'])==f['k'] and int(r['target'])==f['target']
        assert int(r['step'])==f['last']+(16 if r['stage']=='delay' else 0)
        k=(i,r['stage']);assert k not in S;S[k]=r['target']==r['prediction']
    block=np.array([[S[f['id'],'delay'] for f in facts if f['pool']=='main' and f['k']==k] for k in bins],dtype=float)
    assert block.shape==(9,128);scores.append(block)
    obj=dict(initial=setup['init_sha256'],parameters=setup['parameters'],full_nll=vals,gate_nll=[vals[k] for k in cfg['gate_steps']],
        hit_counts=block.sum(1).astype(int).tolist(),recall=block.mean(1).tolist(),
        final64_training_nll=float(np.mean([float(r['nll']) for r in trace[-64:]])))
    for n,mx in [('all',256),('low',8)]:
        ids=[f['id'] for f in facts if f['pool']=='cal' and f['k']<=mx]
        a=np.array([S[i,'immediate'] for i in ids]);b=np.array([S[i,'delay'] for i in ids])
        gain=int((~a & b).sum());flip=int((a!=b).sum())
        obj[n]=dict(n=len(ids),gains=gain,flips=flip)
        cal_ok &= gain/len(ids)<=.05 and flip/len(ids)<=.10
    y=obj['recall']
    crossing=[float(bins[j]*2**((.5-y[j])/(y[j+1]-y[j]))) for j in range(8) if y[j]<.5<=y[j+1]]
    obj['exposure50']=crossing[0] if len(crossing)==1 else None
    out[mode]=obj
assert out['bf16']['initial']==out['nvfp4']['initial']
rel=np.array(out['nvfp4']['gate_nll'])/out['bf16']['gate_nll']-1
diff=(scores[0]-scores[1])[:4];idx=np.random.default_rng(174438191).integers(0,128,(5000,4,128))
ci=np.quantile(diff[np.arange(4)[None,:,None],idx].mean((1,2)),[.025,.975])
bf=out['bf16']['recall'];span=max(bf)-min(bf)>=.25 and min(bf)<=.5<=max(bf)
okloss=bool(max(abs(rel))<=.02)
b=out['bf16']['exposure50'];n=out['nvfp4']['exposure50']
if not(okloss and cal_ok and span):verdict='acceptance_conditions_failed'
elif ci[0]>0 and b is not None and n is not None and n>b:verdict='positive'
elif ci[1]<0 or (ci[0]>=-.03 and ci[1]<=.03):verdict='negative'
else:verdict='inconclusive'
out.update(verdict=verdict,relative_nll_gaps=rel.tolist(),loss_gate=okloss,cal_gate=cal_ok,span_gate=span,low_diff=float(diff.mean()),low_ci=ci.tolist())
(p/'summary.json').write_text(json.dumps(out,indent=2))
print(json.dumps({k:out[k] for k in ['verdict','relative_nll_gaps','cal_gate','span_gate','low_diff','low_ci']},indent=2))
