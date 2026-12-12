"""Merge locked answer positions with paired trajectories; retain all denominators."""
from collections import Counter,defaultdict
from pathlib import Path
import csv,json,statistics
out=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def dump(name,value):(out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
meta=read(out/'key.json')
labels={}; A=[];B=defaultdict(dict)
decisions=read(out/'spot-decisions.json') if (out/'spot-decisions.json').exists() else {}
for id,m in meta.items():
    t=decisions.get(id,{}).get('thinking',read(out/'locked'/(id+'.json')))
    fpath=out/'fate'/(id+'.json')
    fate=decisions.get(id,{}).get('fate',read(fpath) if fpath.is_file() else {})
    st=t['status'];a=t['t_ans']
    any_status='Y' if st=='Y' else fate.get('anywhere','U')
    stage='thinking' if st=='Y' else fate.get('first_stage','uncertain')
    if stage=='thinking' and st!='Y':raise ValueError(('unreconciled thinking status',id,t,fate))
    if st=='Y' and fate and (fate['anywhere']!='Y' or fate['first_stage']!='thinking'):raise ValueError(('fate conflict',id,t,fate))
    assert (a is not None)==(st=='Y') and (a is None or 1<=a<=m['L'])
    e=m['first_error']
    def pos(k):return int(e[k]) if e[k] else None
    error,fix=pos('error_end'),pos('repair_end')
    r=dict(blind_id=id,problem_id=m['pid'],seed=m['seed'],model=m['model'],ledger=m['ledger'],L=m['L'],has_adopted_correct={'Y':True,'N':False,'U':None}[any_status],first_stage=stage,think_status=st,t_ans=a,answer_quote=t['quote'],answer_reason=t['reason'],segment=t['seg'],post_ans_fate=fate.get('fate'),fate_quote=fate.get('quote'),fate_reason=fate.get('reason'),closed=m['closed'],finish=m['finish'],first_error_status=e['status'],t_err=error,t_fix=fix,first_error_recovery=e['recovery'])
    if m['ledger']=='A':
        early=error is not None and error<=4096
        if any_status=='N' and st=='N':bucket='never_early_unrepaired' if early and e['recovery']=='unresolved' else 'never_other'
        elif any_status=='Y' and fate.get('fate') in ['wrong_replacement','verification_cut','other_think_cut']:bucket='solved_then_wrong_or_unclosed'
        elif any_status=='Y' and fate.get('fate') in ['final_truncation','format_extraction']:bucket='solved_delivery_failure'
        else:bucket='unresolved'
        r['A_bucket']=bucket; A.append(r)
    else:B[r['problem_id'],r['seed']][r['model']]=r
    labels[id]=r
assert len(A)==33 and len(B)==75 and len(labels)==183
pairs=[]
for (pid,seed),v in B.items():
    b,w=v['bf16'],v['w3a16_gptq_cot'];full=w['L']-b['L'];assert full>=1024
    pre=post=None
    if b['t_ans'] is not None and w['t_ans'] is not None:
        pre=w['t_ans']-b['t_ans']; post=(w['L']-w['t_ans'])-(b['L']-b['t_ans']);assert pre+post==full
    te,tf,ta=w['t_err'],w['t_fix'],w['t_ans'];window=None
    if ta is None:group='no_thinking_endpoint'
    elif w['first_error_status']=='uncertain':group='first_error_uncertain'
    elif te is None or te>ta:group='no_confirmed_first_error_by_answer'
    elif tf is not None and tf<=ta:group='error_repaired_by_answer';window=tf-te;assert window>=0
    elif tf is not None:group='repair_after_answer'
    else:group='error_seen_repair_not_demonstrated_by_answer'
    pairs.append(dict(problem_id=pid,seed=seed,bf_id=b['blind_id'],w3_id=w['blind_id'],L_bf16=b['L'],L_w3=w['L'],t_ans_bf16=b['t_ans'],t_ans_w3=ta,delta_L=full,delta_pre=pre,delta_post=post,W3_error_group=group,W3_err_to_fix_window=window))
def csvfile(name,rs):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rs[0].keys());w.writeheader();w.writerows(rs)
csvfile('ledger-A.csv',A);csvfile('ledger-B.csv',pairs)
(out/'labels.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in labels.values()))
def agg(rs):
    complete=[r for r in rs if r['delta_pre'] is not None]
    return dict(n=len(rs),complete=len(complete),all_extra=sum(r['delta_L'] for r in rs),eligible_extra=sum(r['delta_L'] for r in complete),pre=sum(r['delta_pre'] for r in complete),post=sum(r['delta_post'] for r in complete),pre_dominant=sum(r['delta_pre']>r['delta_post'] for r in complete),post_dominant=sum(r['delta_post']>r['delta_pre'] for r in complete),pre_negative=sum(r['delta_pre']<0 for r in complete),post_negative=sum(r['delta_post']<0 for r in complete))
g=sorted({r['W3_error_group'] for r in pairs})
s=dict(A=dict(n=len(A),buckets=dict(Counter(r['A_bucket'] for r in A)),fates=dict(Counter(r['post_ans_fate'] for r in A)),first_stage=dict(Counter(r['first_stage'] for r in A)),post_close_truncated=[(r['blind_id'],r['A_bucket']) for r in A if r['closed'] and r['finish']=='length']),B=agg(pairs),B_by_seed={k:agg([r for r in pairs if r['seed']==k]) for k in sorted({r['seed'] for r in pairs})},B_by_error={k:agg([r for r in pairs if r['W3_error_group']==k]) for k in g},B_endpoint_exclusions=[r for r in pairs if r['delta_pre'] is None],repair_window_median=statistics.median([r['W3_err_to_fix_window'] for r in pairs if r['W3_err_to_fix_window'] is not None]) if any(r['W3_err_to_fix_window'] is not None for r in pairs) else None,QA=dict(n=183,initial_same_status=0,initial_same_endpoint=0,arbitrations=len(list((out/'arbitrate').glob('T*.json'))),spot_decisions=len(decisions)))
for id in meta:
    x,y=[read(out/d/(id+'.json')) for d in ('read1','read2')]
    s['QA']['initial_same_status']+=int(x['status']==y['status'])
    s['QA']['initial_same_endpoint']+=int((x['status'],x['t_ans'])==(y['status'],y['t_ans']))
dump('summary.json',s);print(json.dumps({k:s[k] for k in ('A','B','QA','B_by_error')},ensure_ascii=False,indent=1))
