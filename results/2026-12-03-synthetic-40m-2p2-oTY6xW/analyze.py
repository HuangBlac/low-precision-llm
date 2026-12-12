"""Compare ID loss, calibrated stability and paired person-level exposure curves."""
from pathlib import Path
import json,csv,sys
import numpy as np
p=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent
meta=json.loads((p/'data.json').read_text());T=meta['steps'];modes=['bf16','nvfp4'];bins=np.array([1,2,4,8,16,32,64,128,256]);gates=[round(T*.875),round(T*.9375),T]
def rows(f):
 with f.open() as h:return list(csv.DictReader(h))
out={};arrays={};person_ids={};valid={}
for m in modes:
    d=p/'output'/m
    assert json.loads((d/'done.json').read_text())['tokens']==meta['train_tokens']
    log=rows(d/'steps.csv')
    assert [int(r['step']) for r in log]==list(range(1,T+1))
    setup=json.loads((d/'setup.json').read_text()); assert setup['input_hashes']==meta['hashes']
    vals=[json.loads(x) for x in (d/'validation.jsonl').read_text().splitlines()]
    valid[m]={(r['step'],r['readout']):r['nll'] for r in vals}
    mm=rows(d/'main.csv')
    for step,ev in sorted({(int(r['step']),r['readout']) for r in mm}):
        rec=[r for r in mm if int(r['step'])==step and r['readout']==ev]
        people={}
        for r in rec:
            key=int(r['k']),int(r['person'])
            a=people.setdefault(key,{});att=int(r['a']);assert att not in a;a[att]=int(r['hit'])
        assert len(people)==1800 and all(len(v)==6 for v in people.values())
        ids=[[person for c,person in sorted(people) if c==k] for k in bins]
        if person_ids: assert ids==person_ids['order']
        else:person_ids['order']=ids
        arr=np.array([[sum(people[(k,person)].values())/6 for person in g] for k,g in zip(bins,ids)])
        assert arr.shape==(9,200); arrays[m,step,ev]=arr
    cal=rows(d/'cal.csv')
    groups={}
    for r in cal:
        key=int(r['person']),int(r['a']),int(r['k'])
        pair=groups.setdefault(key,{})
        lag=int(r['lag']);assert lag not in pair;pair[lag]=(int(r['step']),int(r['hit']))
    assert len(groups)==sum(meta["cal_people_per_bin"])*6
    assert all(v[16][0]-v[0][0]==16 for v in groups.values())
    stats={}
    for label,limit in [('all',256),('low',8)]:
        pairs=[(x[0][1],x[16][1]) for (i,a,k),x in groups.items() if k<=limit];n=len(pairs)
        gain=sum(b>a for a,b in pairs);flip=sum(a!=b for a,b in pairs)
        stats[label]=dict(n=n,wrong_to_right=gain,all_flips=flip,gain_share=gain/n,flip_share=flip/n)
    out[m]=dict(parameters=setup['parameters'],init=setup['initial'],nll=[valid[m][g,'bf16'] for g in gates],cal=stats,recall=arrays[m,T,'bf16'].mean(1).tolist(),median_train_step_seconds=float(np.median([float(r['seconds']) for r in log[5:-1]])))
assert out['bf16']['init']==out['nvfp4']['init']
def crossed(curve,lev):
    if lev<=curve[0] or lev>max(curve):return None
    hits=[i+(lev-curve[i])/(curve[i+1]-curve[i]) for i in range(8) if curve[i]<lev<=curve[i+1]]
    return hits[0] if len(hits)==1 else None
def shifts(b,n):
    ds={}
    for v in range(20,81,10):
        x,y=crossed(b,v/100),crossed(n,v/100)
        if x is not None and y is not None:ds[str(v)]=float(2**(y-x))
    return dict(by_level=ds,geomean=float(np.exp(np.mean(np.log(list(ds.values()))))) if ds else None)
for ev in ['bf16','nvfp4']:
    n=arrays['nvfp4',T,ev].mean(1)
    token=shifts(arrays['bf16',T,'bf16'].mean(1),n)
    target=valid['nvfp4'][T,ev]
    steps=sorted(k[1] for k in arrays if k[0]=='bf16' and k[-1]=='bf16')
    crossing=[(l,r) for l,r in zip(steps,steps[1:]) if valid['bf16'][l,'bf16']>=target>valid['bf16'][r,'bf16']]
    match=None
    if target==valid['bf16'][T,'bf16']:match=token
    elif len(crossing)==1:
        l,r=crossing[0]
        a,b=[valid['bf16'][s,'bf16'] for s in [l,r]]
        frac=(a-target)/(a-b)
        curve=((1-frac)*arrays['bf16',l,'bf16']+frac*arrays['bf16',r,'bf16']).mean(1)
        match=shifts(curve,n);match['bracket']=[l,r]
    out['readout_'+ev]=dict(token_matched=token,loss_matched=match,nvfp4_nll=target,nvfp4_recall=n.tolist())
b,n=[arrays[m,T,'bf16'] for m in modes]
diff=(b-n)[:4]
rng=np.random.default_rng(meta['seed']);ind=rng.integers(0,200,size=(5000,4,200))
ci=np.quantile(diff[np.arange(4)[None,:,None],ind].mean((1,2)),[.025,.975])
gap=(np.array(out['nvfp4']['nll'])/out['bf16']['nll']-1)
loss_ok=bool(max(abs(gap))<=.02)
cal_ok=all(v['gain_share']<=.05 and v['flip_share']<=.10 for m in modes for v in out[m]['cal'].values())
curve=b.mean(1);span_ok=bool(np.ptp(curve)>=.25 and crossed(curve,.5) is not None)
mult=out['readout_bf16']['token_matched']['by_level'].get('50')
if not(loss_ok and cal_ok and span_ok):verdict='acceptance_conditions_failed'
elif ci[0]>0 and mult is not None and mult>1:verdict='positive'
elif ci[1]<0 or (ci[0]>=-.03 and ci[1]<=.03):verdict='negative'
else:verdict='inconclusive'
out.update(seed=meta['seed'],steps=T,train_tokens=meta['train_tokens'],gate_steps=gates,relative_gaps=gap.tolist(),loss_ok=loss_ok,cal_ok=cal_ok,span_ok=span_ok,low_diff=float(diff.mean()),low_ci=ci.tolist(),verdict=verdict,selection=json.loads((p/'output/selected.json').read_text()),benchmark=[json.loads(f.read_text()) for f in sorted((p/'output').glob('bench-*.json'))])
(p/'summary.json').write_text(json.dumps(out,indent=2))
print(verdict,gap,out['low_diff'],ci,out['readout_bf16']['token_matched'])
