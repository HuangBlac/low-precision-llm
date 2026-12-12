"""Compute question-clustered independent Phase 2A endpoints."""
from collections import Counter
from pathlib import Path
from math import comb
import json
import numpy as np
import sys

run=Path(sys.argv[1])
protocol_version='v3-phase2a-independent-20261211'
SEEDS=(174438191,135725581)
BACKENDS=('native-bf16','native-w3','eager-bf16','eager-w3')
def read(name):
    return [json.loads(line) for line in (run/name).read_text().splitlines()]
def interval(samples):
    return np.quantile(samples,[.025,.975]).tolist()
def stats(x):
    x=np.asarray(x)
    assert x.ndim==1 and x.size
    if x.size==len(ids):
        indices=resample
    else:
        indices=np.random.default_rng(SEEDS[0]).integers(0,len(x),size=(20000,len(x)))
    return {'n':len(x),'mean':float(x.mean()),'ci95':interval(x[indices].mean(axis=1)),
            'negative':int((x<0).sum())}
def margin(c,w,field='mean_logp'):
    return c[field]-w[field]
def max_inconsistent(k,n):
    if k==n:
        return 1.
    low,hi=k/n,1.
    for _ in range(60):
        mid=(low+hi)/2
        value=sum(comb(n,i)*mid**i*(1-mid)**(n-i) for i in range(k+1))
        if value>.05:
            low=mid
        else:
            hi=mid
    return hi

frozen=read('tokenized.jsonl')
manifest={(r['problem_id'],r['position_type']):r for r in frozen}
ids=list(dict.fromkeys(r['problem_id'] for r in frozen))
resample=np.random.default_rng(SEEDS[0]).integers(0,len(ids),size=(20000,len(ids)))
all_scores={}
for backend in BACKENDS:
    data=json.loads((run/f'{backend}.json').read_text())
    all_scores[backend]={}
    assert len(data['records'])==len(ids)*4
    for r in data['records']:
        key=r['problem_id'],r['position_type']
        item=manifest[key]
        assert item['input_sha256']==r['input_sha256']
        assert item['candidate_token_ids'][r['label']][r['index']]==[t['token_id'] for t in r['tokens']]
        all_scores[backend][(*key,r['label'])]=r
assert all(len(v)==len(ids)*4 for v in all_scores.values())
per_question={}
for key,row in manifest.items():
    report={}
    for backend,data in all_scores.items():
        c,w=data[(*key,'correct')],data[(*key,'wrong')]
        tokens=[([t['token_id'] for t in r['tokens']]) for r in (c,w)]
        div=next((i for i,(a,b) in enumerate(zip(*tokens)) if a!=b),None)
        report[backend]={'mean_margin':margin(c,w),'sum_margin':margin(c,w,'total_logp'),
                         'entropy_u':c['tokens'][0].get('entropy')}
        if div is not None:
            t1,t2=c['tokens'][div],w['tokens'][div]
            report[backend]['branch_margin']=t1['lp']-t2['lp']
            report[backend]['top2_gap']=t1['top2'][0][1]-t1['top2'][1][1]
            report[backend]['residual_l2_mean']=t1.get('residual_l2_mean')
        report['single_token_matched_suffix']=len(tokens[0])==len(tokens[1]) and sum(a!=b for a,b in zip(*tokens))==1
        report['shared_candidate_stem']=tokens[0][:div] if div is not None else None
    per_question.setdefault(key[0],{})[key[1]]=report
piv=[per_question[i]['pivot'] for i in ids]
norm=[per_question[i]['normal'] for i in ids]
def deltas(x,field='mean_margin'):
    return np.array([v['native-w3'][field]-v['native-bf16'][field] for v in x])
p,n=deltas(piv),deltas(norm)
def check_calipers(i):
    st=manifest[i,'pivot']
    co=manifest[i,'normal']
    lengths=lambda r:np.mean([len(seq) for variants in r['candidate_token_ids'].values() for seq in variants])
    ratio=st['prefix_tokens_only']/co['prefix_tokens_only']
    ratio_c=lengths(st)/lengths(co)
    both=per_question[i]
    diff=abs(both['pivot']['eager-bf16']['entropy_u']-both['normal']['eager-bf16']['entropy_u'])
    return .5<=ratio<=2 and .5<=ratio_c<=2 and diff<=1
match=[j for j,i in enumerate(ids) if check_calipers(i)]
def comparison(data):
    nv=np.array([v['native-w3']['mean_margin'] for v in data])
    hf=np.array([v['eager-w3']['mean_margin'] for v in data])
    bf=np.array([v['native-bf16']['mean_margin'] for v in data])
    return {'w3_backend_same_rank':int((np.sign(nv)==np.sign(hf)).sum()),'total':len(data),
            'w3_backend_abs_margin_mean':float(abs(nv-hf).mean()),
            'w3_backend_abs_margin_max':float(abs(nv-hf).max()),
            'w3_rank_flips_to_error':int(((bf>0)&(nv<0)).sum()),
            'w3_rank_flips_to_correct':int(((bf<0)&(nv>0)).sum())}
a=stats(p);b=stats(p-n)
out={
    'protocol':protocol_version,'questions':len(ids),
    'target_w3_minus_bf16':a,'normal_w3_minus_bf16':stats(n),
    'target_minus_normal_quantization_shift':b,
    'selective_margin_replicated':bool(a['ci95'][1]<0 and b['ci95'][1]<0),
    'caliper_matched':{'target':stats(p[match]),'target_minus_normal':stats((p-n)[match])} if match else None,
    'sum_logprob_sensitivity':{'target':stats(deltas(piv,'sum_margin')),
        'target_minus_normal':stats(deltas(piv,'sum_margin')-deltas(norm,'sum_margin'))},
    'backend_fixed_candidates':{'pivot':comparison(piv),'normal':comparison(norm)},
    'controlled_single_token_positions':sum(v['single_token_matched_suffix'] for v in piv)
}
def save(name,data):
    with (run/name).open('x') as f:
        json.dump(data,f,ensure_ascii=False,indent=2)
if len(sys.argv)>2 and sys.argv[2]=='margin-only':
    save('margin-summary.json',out)
    save('margin-per-question.json',per_question)
    print(json.dumps(out,ensure_ascii=False,indent=2))
    sys.exit()
blind={r['id']:r for r in read('blind.jsonl')}
keys=read('blind-key.jsonl')
grades={}
for phase in ('grade1','grade2','adjudicate'):
    grades[phase]={f.stem:json.loads(f.read_text()) for f in (run/phase).glob('P*.json')}
adoption={}
stage_agreement=Counter()
scored=[]
for r in keys:
    j=r['id']
    a,b=(grades[name].get(j) for name in ('grade1','grade2'))
    c=grades['adjudicate'].get(j)
    stage_agreement['base_coverage']+=bool(a and b)
    stage_agreement['exact']+=bool(a and b and a[1]==b[1])
    stage_agreement['first_error_agreement']+=bool(a and b and ((a[1]=='E')==(b[1]=='E')))
    if c is not None:
        stage_agreement['arbitrated']+=1
    accepted=c or (a if a and b and a[1]==b[1] else None)
    if accepted:
        _,status,quote,reason=accepted
        assert not quote or quote in blind[j]['text']
    else:
        status,quote,reason='U','','Missing consistent grade or unresolved adjudication.'
        stage_agreement['missing_or_disputed']+=1
    adoption[r['problem_id'],r['seed'],r['backend']]=status
    scored.append({**r,'status':status,'quote':quote,'reason':reason})
status={}
for backend in ('native-bf16','native-w3','eager-w3'):
    status[backend]=np.array([[adoption[i,seed,backend] for seed in SEEDS] for i in ids])
nat,eager=status['native-w3'],status['eager-w3']
nat_err=(nat=='E');eager_err=(eager=='E')
nat_valid=np.isin(nat,['E','C']);eager_valid=np.isin(eager,['E','C'])
def diff(a,b):
    return stats((a.astype(float)-b).mean(axis=1))
error_delta=diff(nat_err,eager_err)
valid_delta=diff(nat_valid,eager_valid)
lower=diff(nat_err,eager_err|~eager_valid)
upper=diff(nat_err|~nat_valid,eager_err)
extreme=[lower['ci95'][0],upper['ci95'][1]]
inconsistent=int(np.any((nat_err!=eager_err)|~nat_valid|~eager_valid,axis=1).sum())
conservative=max_inconsistent(inconsistent,len(ids)) if inconsistent<=5 else None
within=lambda ci:ci[0]>-.05 and ci[1]<.05
favorable=(within(error_delta['ci95']) and within(valid_delta['ci95']) and within(extreme)
           and (conservative is None or conservative<.05))
out['free_behavior']={
 'per_model_seed_counts':{backend:{str(s):dict(Counter(v[:,j])) for j,s in enumerate(SEEDS)}
                         for backend,v in status.items()},
 'per_seed_native_vs_eager_paired_status':{str(s):dict(Counter(f'{a}/{b}' for a,b in zip(nat[:,j],eager[:,j])))
                                          for j,s in enumerate(SEEDS)},
 'native_minus_eager_first_error':error_delta,
 'native_minus_eager_evaluable':valid_delta,
 'uncertain_case_delta_ci_envelope':extreme,
 'question_any_error_disagreement_or_uncertain':inconsistent,
 'sparse_exact_upper':conservative,
 'equivalence_confirmed':bool(favorable),
 'blind_grades':dict(stage_agreement),
 'native_w3_minus_bf16_first_error':diff(nat_err,status['native-bf16']=='E')
}
source={b:{(r['problem_id'],r['seed']):r['token_ids'] for r in read(b+'-free.jsonl')}
        for b in ('native-w3','eager-w3')}
eligible=Counter()
covered=[]
for i,margins in zip(ids,piv):
    if not margins['single_token_matched_suffix']:
        continue
    stem=margins['shared_candidate_stem']
    for backend in source:
        for seed in SEEDS:
            output=source[backend][i,seed]
            if len(output)>len(stem) and output[:len(stem)]==stem:
                eligible[backend+'_natural_stem_reached']+=1
                label=adoption[(i,seed,backend)]
                eligible[backend+'_natural_stem_reached_first_error']+=label=='E'
                if backend=='native-w3' and label in ('C','E'):
                    covered.append(dict(problem_id=i,seed=seed,error=label=='E',
                        branch_risk=-margins['native-w3']['branch_margin'],
                        top2_risk=-margins['native-w3']['top2_gap'],
                        residual_risk=-margins['eager-bf16']['residual_l2_mean']))
out['natural_coverage']={'all_trials_per_backend':len(ids)*2,
                          'all_first_errors_per_backend':{'native-w3':int(nat_err.sum()),
                                                        'eager-w3':int(eager_err.sum())},
                          **eligible}
def auroc_ap(items, field):
    errors=sum(r['error'] for r in items)
    normals=len(items)-errors
    groups={}
    for r in items:
        groups.setdefault(r[field],[]).append(r['error'])
    seen_err=seen_norm=0
    area=ap=0.
    for score in sorted(groups,reverse=True):
        grp=groups[score]
        err=sum(grp)
        neg=len(grp)-err
        area+=(seen_err+err/2)*neg
        seen_err+=err
        seen_norm+=neg
        ap+=(err/errors)*seen_err/(seen_err+seen_norm)
    return {'auroc':area/(errors*normals),'average_precision':ap}
counts=Counter(r['error'] for r in covered)
out['natural_monitor_prediction']={
    'evaluable_trials_on_common_coverage':len(covered),'evaluable_first_errors':counts[True],
    'rows':covered,
    'metrics':{field:auroc_ap(covered,field) for field in ('branch_risk','top2_risk','residual_risk')}
          if min(counts[True],counts[False])>=10 else None
}
for side,mask in [('native_w3_error_bf16_correct', (nat=='E')&(status['native-bf16']=='C')),
                  ('both_correct', (nat=='C')&(status['native-bf16']=='C'))]:
    ii=mask.any(axis=1)
    out[side]={'questions':int(ii.sum()),'margin':stats(p[ii]) if ii.any() else None,
               'target_minus_normal':stats((p-n)[ii]) if ii.any() else None}
with (run/'blind-scored.jsonl').open('x') as f:
    for r in scored:
        f.write(json.dumps(r,ensure_ascii=False)+'\n')
save('summary.json',out)
print(json.dumps(out,ensure_ascii=False,indent=2))
