"""Verify paired records, report-clustered intervals and prespecified decision."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import numpy as np

root=Path(__file__).resolve().parent
def read_lines(name):
    return [json.loads(l) for l in (root/name).read_text().splitlines()]
def read(name):
    return json.loads((root/name).read_text())
audit=read('data-audit.json')
assert hashlib.sha256((root/'cases.jsonl').read_bytes()).hexdigest()==audit['cases_sha256']
cases=read_lines('cases.jsonl')
reports={s:{r['report'] for r in cases if r['split']==s} for s in ('train','dev','test')}
assert not (reports['dev'] & reports['test'] or reports['dev'] & reports['train'] or reports['train'] & reports['test'])
modes=['bf16','nvfp4']
checks=[0,32,64,96,128]
pred={}
config={}
times={}
for mode in modes:
    config[mode]=read(f'{mode}-config.json')
    records=read_lines(f'{mode}-predictions.jsonl')
    for k in checks:
        for split in ['dev','test']:
            group=[r for r in records if r['step']==k and r['split']==split]
            lookup={(r['page'],r['cond']):r for r in group}
            assert len(lookup)==len(group)==2*audit['pages'][split]
            pred[mode,k,split]=lookup
    steps=read_lines(f'{mode}-steps.jsonl')
    assert [r['step'] for r in steps]==list(range(1,129))
    times[mode]={'train_seconds':sum(r['sec'] for r in steps), 'input_tokens':sum(r['input_tokens'] for r in steps),
                 'supervised_labels':len(steps)*config[mode]['batch']}
for key in ['seed','stream_sha256','model_sha256','params','trainable','projection_count','letters','steps','batch']:
    assert config['bf16'][key]==config['nvfp4'][key]
for split in ('dev','test'):
    assert pred['bf16',0,split]==pred['nvfp4',0,split]
def mean(v):return float(np.mean(v))
def overview(mode,k,split):
    g=pred[mode,k,split]
    pages=sorted({x for x,_ in g})
    u=np.array([g[x,'usual']['correct'] for x in pages],dtype=bool)
    v=np.array([g[x,'variant']['correct'] for x in pages],dtype=bool)
    return {'n_tables':len(pages),'usual_correct':int(u.sum()),'variant_correct':int(v.sum()),
            'accuracy':mean((u.astype(int)+v.astype(int))/2),
            'nll':mean([r['nll'] for r in g.values()]),
            'nll_by_condition':{cond:mean([g[x,cond]['nll'] for x in pages]) for cond in ['usual','variant']},
            'changed_choice_after_year_change':sum(g[x,'usual']['pred']!=g[x,'variant']['pred'] for x in pages),
            'choice_histogram':dict(sorted(Counter(r['pred'] for r in g.values()).items())),
            'usual_ok_variant_wrong':int((u & ~v).sum()),
            'usual_wrong_variant_ok':int((~u & v).sum()),'both_ok':int((u & v).sum()),
            'open_vocab_letter_acc':mean([r['open_top_id']==config[mode]['letters'][r['gold']] for r in g.values()]),
            'error_counts':{cond:dict(Counter(g[x,cond]['error'] for x in pages)) for cond in ['usual','variant']}}
trajectory={m:{k:{s:overview(m,k,s) for s in ('dev','test')} for k in checks} for m in modes}
def dev_diff(i,j):
    return abs(trajectory['bf16'][i]['dev']['nll']-trajectory['nvfp4'][j]['dev']['nll'])
selected=min(((i,j) for i in checks[1:] for j in checks[1:] if abs(i-j)<=32),
             key=lambda ij:(dev_diff(*ij),-min(ij),-max(ij)))
def comparison(i,j):
    aa,bb=pred['bf16',i,'test'],pred['nvfp4',j,'test']
    keys=sorted({k for k,_ in aa})
    uid={r:i for i,r in enumerate(sorted({aa[x,'usual']['report'] for x in keys}))}
    groups=np.array([uid[aa[x,'usual']['report']] for x in keys])
    def field(data,g,name):return np.array([data[x,g][name] for x in keys])
    a,b=(field(aa,c,'correct').astype(int) for c in ['usual','variant'])
    c,d=(field(bb,h,'correct').astype(int) for h in ['usual','variant'])
    mask=(a*c).astype(bool)
    rng=np.random.default_rng(174438191)
    ng=len(uid)
    weights=rng.multinomial(ng,np.full(ng,1/ng),size=5000)[:,groups]
    def interval(delta,mask=None):
        den=np.ones(len(keys)) if mask is None else mask.astype(float)
        boot_den=weights@den
        valid=boot_den>0
        if not den.sum():
            return {'value':None,'ci95':[None,None]}
        draws=((weights@(delta*den))[valid])/boot_den[valid]
        return {'value':float(sum(delta*den)/sum(den)),'ci95':np.quantile(draws,[.025,.975]).tolist()}
    nll=sum(field(bb,g,'nll')-field(aa,g,'nll') for g in ('usual','variant'))/2
    return dict(bf16_step=i,nvfp4_step=j, dev_abs_nll_difference=dev_diff(i,j),
                test_nll_fp4_minus_bf16=interval(nll),
                overall_bf16_minus_fp4=interval((a+b-c-d)/2),
                usual_bf16_minus_fp4=interval(a-c),variant_bf16_minus_fp4=interval(b-d),
                condition_interaction_bf16_minus_fp4=interval((b-a)-(d-c)),
                both_usual_correct_n=int(mask.sum()),both_usual_correct_reports=len(set(groups[mask])),
                both_usual_correct_variant_bf_only=int(np.sum(mask & (b>d))),
                both_usual_correct_variant_fp4_only=int(np.sum(mask & (b<d))),
                both_usual_correct_variant_both=int(np.sum(mask & (b*d>0))),
                both_usual_correct_variant_neither=int(np.sum(mask & (b+d==0))),
                conditional_bf16_minus_fp4=interval(b-d,mask))
endpoint=comparison(128,128); match=comparison(*selected)
end=trajectory['bf16'][128]['test']
base=trajectory['bf16'][0]['test']
capable=end['usual_correct']/end['n_tables']>=.5 and (end['usual_correct']-base['usual_correct'])/end['n_tables']>=.1
nll=match['test_nll_fp4_minus_bf16']['ci95']
equiv=match['dev_abs_nll_difference']<=.05 and nll[0]>=-.10 and nll[1]<=.10
effect=match['conditional_bf16_minus_fp4']
if not capable or not equiv or effect['value'] is None: verdict='inconclusive_gate_failed'
elif effect['value']>=.05 and effect['ci95'][0]>0: verdict='single_seed_positive_replicate'
elif effect['ci95'][1]<.05: verdict='five_point_disadvantage_excluded_in_this_setting'
else: verdict='inconclusive_interval'
summary={'task':'Report-disjoint FinQA-table 4-choice signed-change calculation; same table, different target year',
         'seed':174438191,'models':'Qwen2.5-0.5B Base, 494032768 trainable parameters; 168 transformer projections',
         'data':audit,'training':times,'test_reports':len(reports['test']),
         'baseline_test':base,'endpoint_test_by_mode':{m:trajectory[m][128]['test'] for m in modes},
         'matched_test_by_mode':{m:trajectory[m][k]['test'] for m,k in zip(modes,selected)},
         'endpoint':endpoint,'dev_selected_pair':match,'bf16_capability_gate':bool(capable),
         'matched_nll_equivalence_gate':bool(equiv),
         'matched_total_gap_within_3pp_descriptive':abs(match['overall_bf16_minus_fp4']['value'])<=.03,
         'verdict':verdict,'ci_unit':'report cluster within one training seed; accuracy fields on 0-1 scale'}
(root/'trajectory.json').write_text(json.dumps(trajectory,indent=2,allow_nan=False)+'\n')
(root/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
print(json.dumps(summary,indent=2))
