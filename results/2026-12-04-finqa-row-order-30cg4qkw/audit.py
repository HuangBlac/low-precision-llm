import sys,json,hashlib
from pathlib import Path
from decimal import Decimal
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parent
P=ROOT.parent/'2026-12-04-finqa-calibrated-7z9ogu8y'
sys.path.insert(0,str(P))
from run import evaluate,tok,AutoModelForCausalLM,torch
from task import SOURCE,sha
from source_builder import make_pair

def load(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
used={json.loads(s)['report'] for s in SOURCE.read_text().splitlines()}
orig=Path('/tmp/lp-finqa-train-20261204.json')
assert sha(orig)=='49f237eb9779b569473b26b08048867d04635a7cc39ad6a7a5664c55bb428db6'
seen={json.dumps(r['table'],sort_keys=True) for r in load(orig)}
pages=set(); tasks=[]; attrs={}; source_digests={}
for split in ('dev','test'):
    path=Path('/tmp/fqa-order-20261204-'+split+'.json')
    source_digests[split]=sha(path)
    for item in load(path):
        page=item['id'].rsplit('-',1)[0];report=page.rsplit('/',1)[0]
        raw=json.dumps(item['table'],sort_keys=True)
        if report in used or page in pages or raw in seen: continue
        pages.add(page);seen.add(raw)
        case=make_pair(item['table'],page)
        if not case:continue
        lines=case['prompts']['usual'].splitlines()
        names=[s.split(' | ')[0] for s in lines[1:3]]
        years=sorted(map(int,lines[0].split(' | ')[1:]))
        values={tuple(k):v for k,v in zip(case['option_semantics'],case['options'])}
        for target in (0,1):
            for swap in (0,1):
                for reverse in (0,1):
                    for lower in (0,1):
                        pos={target:swap,1-target:swap^reverse}
                        body=[]
                        for row in ([1-target,target] if lower else [target,1-target]):
                            l,h=([2,1] if not pos[row] else [1,2])
                            body.append(f"{names[row]} | Start {years[0]}: {values[row,l][1]} | Left: {years[l]} = {values[row,l][0]} | Right: {years[h]} = {values[row,h][0]}")
                        opts=[values[target,j] for j in ([2,1] if not swap else [1,2])]
                        prompts={g:'\n'.join(body+[f"Change in {names[target]} from start: take the ending value for {years[j]}. Which column supplies it?",'Column:']) for g,j in [('usual',2),('variant',1)]}
                        gold={'usual':swap,'variant':1-swap}
                        key=f'{page}|{target}{swap}{reverse}{lower}'
                        tasks.append(dict(page=key,report=report,split='test',prompts=prompts,token_ids={g:tok.encode(s,add_special_tokens=False) for g,s in prompts.items()},options=opts,gold=gold,gold_answers={g:str(Decimal(opts[j][0])-Decimal(opts[j][1])) for g,j in gold.items()}))
                        attrs[key]=(page,report,target,swap,reverse,lower)
assert len(attrs)==len(tasks) and tasks
meta=dict(pages=len({v[0] for v in attrs.values()}),reports=len({v[1] for v in attrs.values()}), excluded_reports=len(used),source_digests=source_digests,questions=len(tasks)*2,protocol_sha=sha(ROOT/'protocol.md'))
save(ROOT/'sample.json',meta);print(meta,flush=True)
pred={}
for mode in ('bf16','fp-match','fp-equal'):
    path=P/'weights'/mode
    if mode!='fp-equal':
        cfg=load(P/('lock.json' if mode=='bf16' else 'fp-match.json'))
        assert sha(path/'model.safetensors')==cfg['weight_sha']
    model=AutoModelForCausalLM.from_pretrained(path,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).to('mps').eval()
    records=evaluate(model,tasks,'test');pred[mode]={(v['page'],v['cond']):v for v in records}
    with (ROOT/(mode+'-predictions.jsonl')).open('x') as f:
        for v in records:f.write(json.dumps(v)+'\n')
    del model;torch.mps.empty_cache();print(mode,'done',flush=True)
keys=list(pred['bf16']); assert len(keys)==meta['questions']
reports=sorted({a[1] for a in attrs.values()})
W=np.random.default_rng(174438191).multinomial(len(reports),np.ones(len(reports))/len(reports),size=5000)
def metric(vals,weights,ids):
    z=np.array([reports.index(i) for i in ids]);x=np.bincount(z,weights=vals,minlength=len(reports));n=np.bincount(z,weights=weights,minlength=len(reports))
    den=W@n; good=den>0
    return dict(value=sum(vals)/sum(weights),ci95=np.quantile((W@x)[good]/den[good],[.025,.975]).tolist())
def comp(mode,subset):
    a=[pred['bf16'][k] for k in subset];b=[pred[mode][k] for k in subset];rep=[x['report'] for x in a]
    return dict(questions=len(a),bf_correct=sum(x['ok'] for x in a),fp_correct=sum(x['ok'] for x in b),
                bf_only=sum(x['ok'] and not y['ok'] for x,y in zip(a,b)),fp_only=sum(y['ok'] and not x['ok'] for x,y in zip(a,b)),
                accuracy_bf_minus_fp=metric([float(x['ok'])-y['ok'] for x,y in zip(a,b)],[1]*len(a),rep),
                nll_fp_minus_bf=metric([y['nll']-x['nll'] for x,y in zip(a,b)],[1]*len(a),rep))
def process(mode):
    out={'all':comp(mode,keys)}
    for side in [0,1]:
        for g in ['usual','variant']:
            kk=[(p,c) for p,c in keys if c==g and attrs[p][4:]==(1,side)]
            out[f'opposed_{side}_{g}']=comp(mode,kk)
    tops=[(p,c) for p,c in keys if attrs[p][4:]==(1,0)]
    def pairing(ms,kk,both):
        v=[]
        for p,c in kk:
            b=pred[ms][p,c]['ok'];e=pred[ms][p[:-1]+'1',c]['ok']
            v.append(b and e if both else int(b)-int(e))
        return v
    for tag,kk,both in [('robust_both_orders',tops,True),('first_minus_last_interaction_usual',[k for k in tops if k[1]=='usual'],False)]:
        b=pairing('bf16',kk,both);f=pairing(mode,kk,both)
        out[tag]=dict(n=len(kk),bf=sum(b),fp=sum(f),delta=metric([int(x)-int(y) for x,y in zip(b,f)],[1]*len(b),[attrs[k[0]][1] for k in kk]))
    return out
m=process('fp-match'); e=process('fp-equal')
ci=m['all']['nll_fp_minus_bf']['ci95']; verified=m['opposed_0_usual']['accuracy_bf_minus_fp']['ci95'][0]>0
save(ROOT/'summary.json',dict(sample=meta,matched=m,equal_step=e,new_panel_loss_equivalent=ci[0]>=-.10 and ci[1]<=.10,primary_gap_replicated=verified,seed=174438191,primary='opposed_0_usual',differences='accuracy BF16 - FP4; NLL FP4 - BF16'))
