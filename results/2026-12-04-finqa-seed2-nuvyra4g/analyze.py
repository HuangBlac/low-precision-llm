import json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
def read(name):return json.loads((R/name).read_text())
def history(mode):
    return {x['step']:x for x in map(json.loads,(R/(mode+'-trace.jsonl')).read_text().splitlines())}
def dataset(mode,step):
    return {(x['page'],x['cond']):x for x in read(f'{mode}-{step:02d}-panel.json')}
def mean(x):return float(np.mean(x))
def compare(i,j):
    b,f=dataset('bf16',i),dataset('nvfp4',j);assert b.keys()==f.keys() and len(b)==1184
    keys=sorted(b);top=[k for k in keys if k[0][-2:]=='10']
    assert len(top)==296
    reps=sorted({z['report'] for z in b.values()});assert len(reps)==33
    W=np.random.default_rng(135725581).multinomial(len(reps),np.ones(len(reps))/len(reps),5000)
    def interval(x,ks):
        ids=[reps.index(b[k]['report']) for k in ks]
        num=np.bincount(ids,weights=x,minlength=len(reps));den=np.bincount(ids,minlength=len(reps))
        D=W@den
        return dict(value=mean(x),ci95=np.quantile((W@num)[D>0]/D[D>0],[.025,.975]).tolist())
    def paired(z):
        vals=[]
        for k in top:
            p,c=k;k2=(p[:-1]+'1',c);a=z[k];last=z[k2]
            assert a['gold']==last['gold']
            m1,m2=a['margin'],last['margin']
            vals.append([a['ok'] and last['ok'],.5*(m1+m2),.5*abs(m1-m2),min(m1,m2)])
        return np.array(vals,dtype=float)
    v,w=paired(b),paired(f)
    def stats(z,x):
        return dict(robust_n=int(x[:,0].sum()),n_pairs=len(x),signal=mean(x[:,1]),order_sensitivity=mean(x[:,2]),
                    worst_margin=mean(x[:,3]),nll=mean([z[k]['nll'] for k in keys]),n_correct=sum(z[k]['ok'] for k in keys),
                    first_recent=sum(z[k]['ok'] for k in top if k[1]=='usual'))
    deltaN=interval([f[k]['nll']-b[k]['nll'] for k in keys],keys)
    devgap=F[j]['nll']-B[i]['nll'];ci=deltaN['ci95']
    units=[k for k in top if k[1]=='usual']
    def four_right(z):
        return np.array([all(z[(p[:-1]+pos,c)]['ok'] for pos in ('0','1') for c in ('usual','variant')) for p,_ in units],dtype=float)
    b4,f4=four_right(b),four_right(f)
    return dict(bf_step=i,fp_step=j,bf=stats(b,v),fp=stats(f,w),robust_diff=interval(v[:,0]-w[:,0],top),
                exploratory_four_pass={'bf':int(b4.sum()),'fp':int(f4.sum()),'groups':len(units),'difference':interval(b4-f4,units)},
                sensitivity_fp_minus_bf=interval(w[:,2]-v[:,2],top),signal_fp_minus_bf=interval(w[:,1]-v[:,1],top),
                first_recent_bf_minus_fp=interval([int(b[k]['ok'])-int(f[k]['ok']) for k in top if k[1]=='usual'],[k for k in top if k[1]=='usual']),
                nll_test_fp_minus_bf=deltaN,dev_nll_gap=devgap,loss_equivalent=bool(abs(devgap)<=.05 and ci[0]>=-.10 and ci[1]<=.10))
B=history('bf16'); F=history('nvfp4')
matched={}
for i in (16,32,56):
    j=min([j for j in F if j and abs(i-j)<=16],key=lambda j:(abs(F[j]['nll']-B[i]['nll']),abs(i-j),j))
    assert j==int(read('matches.json')[str(i)])
    matched[i]=compare(i,j)
fixed={i:compare(i,i) for i in (0,16,32,56,72)}
trace={mode:{i:dict(train_nll=hist[i]['train_balanced']['nll'],dev_nll=hist[i]['nll'],
                        train_acc=mean([hist[i]['train_balanced'][k] for k in ('usual','variant')]),
                        dev_acc=mean([hist[i][k] for k in ('usual','variant')])) for i in fixed}
       for mode,hist in [('bf16',B),('nvfp4',F)]}
m=matched[56]
verdict='replicated_anchor56' if m['loss_equivalent'] and m['robust_diff']['ci95'][0]>0 else ('anchor56_not_loss_matched' if not m['loss_equivalent'] else 'anchor56_disadvantage_not_replicated')
s=dict(seed=135725581,parameters=494032768,reports=33,panel_questions=1184,rowswap_pairs=296,matched=matched,fixed=fixed,
       train_dev=trace,verdict=verdict,units='robust_diff=BF16 minus FP4 as fraction; margins in logits; intervals resample reports within seed')
(R/'summary.json').write_text(json.dumps(s,indent=2,allow_nan=False)+'\n')
print(verdict)
