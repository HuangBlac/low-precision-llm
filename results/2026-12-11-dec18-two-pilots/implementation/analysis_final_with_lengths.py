from pathlib import Path
from collections import Counter
import json
from analyze import rows,store,summarize
p=Path(__file__).parent
A=rows(p/'A-grades.jsonl');B=rows(p/'B-grades-reviewed.jsonl')
result={'sampling_seeds':[174438191,135725581],'resampling':'question-level paired percentile bootstrap, 20000 samples; seeds averaged within question','A':{},'B':{}}
for name,records,intervention,controls,cut,scorer in [('A',A,'correct',['original','paraphrase'],2,lambda r:int(r['label']=='C')),('B',B,'bf16_residual',['w3','w3_writeback'],3,lambda r:-int(r['label']=='E'))]:
 s=result[name];s['counts']={}
 for c in controls+[intervention]:
  s['counts'][c]=dict(Counter(r['label'] for r in records if r['condition']==c))
 s['comparisons']=summarize(records,intervention,controls,scorer)
 for k,v in s['comparisons'].items():
  if name=='B':
   def bound(worst):
    n=0
    for r in records:
     if r['condition'] not in (intervention,k):continue
     tr=r['condition']==intervention
     bad=r['label']=='E' or (r['label'] in ('N','U') and (tr==worst))
     n+=(-1 if tr else 1)*bad
    return n
   v['net_uncertainty_range']=[bound(True),bound(False)]
 s['required_net']=cut
 s['passed']=all(v['net']>=cut and min(v['net_by_seed'].values())>=0 for v in s['comparisons'].values())
raw_a = rows(p/'A-outputs.jsonl')
result['A']['generation']={}
for condition in ('original','correct','paraphrase'):
 arm=[r for r in raw_a if r['condition']==condition]
 result['A']['generation'][condition]={'tokens':sum(r['generated_tokens'] for r in arm),'truncated':sum(r['finish_reason']=='length' for r in arm)}
blind = rows(p/'B-grades.jsonl')
reviews = {r['id']:r for r in json.loads((p/'B-review-decisions.json').read_text())}
def estimate(rows_to_compare):
 return summarize(rows_to_compare,'bf16_residual',['w3'],lambda r:-int(r['label']=='E'))['w3']
result['B']['scoring_sensitivity']={'initial_blinded': estimate(blind)}
alternatives = []
for r in blind:
 i=r['blind_id']
 revised=reviews.get(i,{}).get('label',r['label'])
 alternatives.append({**r,'label':r['label'] if i in ('P0009','P0016','P0042') else revised})
result['B']['scoring_sensitivity']['three_boundary_cases_at_initial_labels']=estimate(alternatives)
third=[{**r,'label':json.loads((p/'blind-B/arithmetic-audit'/(r['blind_id']+'.json')).read_text())[1]} for r in blind]
result['B']['scoring_sensitivity']['additional_blinded_read']=estimate(third)
store(p/'summary.json',result)
