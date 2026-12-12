"""Apply the locked Figure 1 rules only to a complete paired run."""
import csv,json,sys
from pathlib import Path
import numpy as np
root=Path(sys.argv[1])
bins=np.array([1,2,4,8,16,32,64,128,256])
modes=['bf16','nvfp4']
def read(mode):
    setup=json.loads((root/f'{mode}-setup.json').read_text())
    losses=[json.loads(line) for line in (root/f'{mode}-val.jsonl').read_text().splitlines()]
    assert [x['step'] for x in losses]==[1792,1920,2048]
    outcomes={}
    with (root/f'{mode}-facts.csv').open() as f:
        for r in csv.DictReader(f):
            key=(r['pool'],int(r['k']),int(r['id']),r['stage'])
            assert key not in outcomes
            outcomes[key]=(int(r['prediction'])==int(r['target']),int(r['step']),int(r['target']))
    assert len(outcomes)==2*1728
    return setup,np.array([x['nll'] for x in losses]),outcomes
runs=[read(m) for m in modes]
assert runs[0][0]['init_sha256']==runs[1][0]['init_sha256']
assert runs[0][2].keys()==runs[1][2].keys()
for key,row in runs[0][2].items():
    assert row[1:]==runs[1][2][key][1:]
    if key[-1]=='delay':
        assert row[1]-runs[0][2][(*key[:-1],'immediate')][1]==32
out={'validation_nll':{m:r[1].tolist() for m,r in zip(modes,runs)}}
reldiff=runs[1][1]/runs[0][1]-1
out['relative_nll_gap']=reldiff.tolist()
okloss=bool(np.all(np.abs(reldiff)<=.02))
okcal=True
for m,r in zip(modes,runs):
    out[m]={}
    for name,hi in [('all',256),('low',8)]:
        obs=r[2]
        ks=[key for key in obs if key[0]=='cal' and key[1]<=hi and key[3]=='delay']
        a=np.array([obs[(*k[:3],'immediate')][0] for k in ks]); b=np.array([obs[k][0] for k in ks])
        change=np.mean(a!=b);gains=np.mean(~a & b)
        out[m]['cal_'+name]=dict(n=len(a),gain_share=gains,total_flip_share=change)
        okcal=okcal and change<=.10 and gains<=.05
def crossings(curve):
    vals=[float(bins[i]*(bins[i+1]/bins[i])**((.5-curve[i])/(curve[i+1]-curve[i]))) for i in range(8) if curve[i]<.5<=curve[i+1]]
    return vals[0] if len(vals)==1 else None
scores=[]
for m,r in zip(modes,runs):
    levels=np.asarray([[r[2][k][0] for k in sorted(r[2]) if k[0]=='main' and k[1]==b and k[-1]=='delay'] for b in bins],dtype=float)
    assert levels.shape==(9,128)
    scores.append(levels)
    out[m]['recall']=levels.mean(1).tolist()
    out[m]['exposures50']=crossings(out[m]['recall'])
diff=(scores[0]-scores[1])[:4]
rng=np.random.default_rng(174438191)
draws=rng.integers(0,128,size=(5000,4,128))
ci=np.quantile(diff[np.arange(4)[None,:,None],draws].mean((1,2)),[.025,.975])
span=bool(np.ptp(out['bf16']['recall'])>=.25 and min(out['bf16']['recall'])<=.5<=max(out['bf16']['recall']))
out.update(low_diff=float(diff.mean()),low_ci=ci.tolist(),nll_gate=okloss,cal_gate=bool(okcal),span_gate=span)
left=out['bf16']['exposures50'];right=out['nvfp4']['exposures50']
if not(okloss and okcal and span): verdict='acceptance_conditions_failed'
elif ci[0]>0 and left is not None and right is not None and right>left: verdict='positive'
elif ci[1]<0 or (ci[0]>=-.03 and ci[1]<=.03): verdict='negative'
else: verdict='inconclusive'
out['verdict']=verdict
print(json.dumps(out,indent=2))
