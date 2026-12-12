"""Validate final evidence offsets and compute boundary sensitivity from independent annotations."""
from pathlib import Path
import bisect,csv,json,statistics,collections
p=Path(__file__).resolve().parent
read=lambda f:json.loads(f.read_text())
data=read(p/'blinded-text-and-final.json');ends=read(p/'token-end-chars.json');dec=read(p/'spot-decisions.json')
lab={r['blind_id']:r for r in map(json.loads,(p/'labels.jsonl').open())}
pairs=list(csv.DictReader((p/'ledger-B.csv').open()))
assert len(pairs)==75 and len(lab)==183
for id,r in lab.items():
    v=dec.get(id,{}).get('thinking',read(p/'locked'/(id+'.json')))
    if r['think_status']=='Y':
        e=v['char_end'];q=v['quote'];seg=v['seg'];off,t=data[id]['parts'][seg];assert t[e-off-len(q):e-off]==q
        assert bisect.bisect_left(ends[id],e)+1==v['t_ans']==r['t_ans']
allpre=allpost=0
for r in pairs:
    b,w=(lab[r[k]] for k in ('bf_id','w3_id'))
    assert b['think_status']!='U' and w['think_status']!='U'
    def split(x):
        if x['t_ans'] is None:
            assert x['think_status']=='N'
            return x['L'],0
        return x['t_ans'],x['L']-x['t_ans']
    bp,bq=split(b);wp,wq=split(w);allpre+=wp-bp;allpost+=wq-bq
    assert wp-bp+wq-bq==int(r['delta_L'])
sensitivity={}
common=[r for r in pairs if all(lab[r[k]]['think_status']=='Y' and all(read(p/phase/(r[k]+'.json'))['status']=='Y' for phase in ('read1','read2','boundary','locked')) for k in ('bf_id','w3_id'))]
for phase in ('read1','read2','boundary','locked','final'):
    pre=net=0
    for r in common:
        b,w=(lab[r[k]] if phase=='final' else read(p/phase/(r[k]+'.json')) for k in ('bf_id','w3_id'))
        pre+=w['t_ans']-b['t_ans'];net+=int(r['delta_L'])
    sensitivity[phase]=dict(common_pairs=len(common),pre=pre,post=net-pre,pre_share=pre/net)
summary=read(p/'summary.json');summary['B_observed_window_supplement']=dict(pre_or_unsolved=allpre,post=allpost,n=75)
summary['B_boundary_sensitivity_common_pairs']=sensitivity
summary['QA'].update(boundary_reads=len(list((p/'boundary').glob('T*.json'))),boundary_decisions=len(list((p/'boundary-decisions').glob('T*.json'))),primary_spot_decisions=len(read(p/'primary-spot-check.json')))
summary['A_never_other_details']=dict(collections.Counter('early_repaired' if x['t_err'] and x['t_err']<=4096 else 'no_confirmed_early_error' for x in lab.values() if x.get('A_bucket')=='never_other'))
assert allpre+allpost==summary['B']['all_extra']
(p/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print(summary['B_observed_window_supplement'],sensitivity,summary['A_never_other_details'],summary['QA'])
