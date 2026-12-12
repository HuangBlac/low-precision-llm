"""Verify crossed controls and summarize effect of restoring weights on logit(1)-logit(0)."""
import json
from pathlib import Path

out=Path(__file__).resolve().parent
def read(k):return json.loads((out/(k+'.json')).read_text())
paths={r:read('path_'+r) for r in 'BQ'}
names=paths['B']['names'];assert names==paths['Q']['names']
p={r:paths[r]['margins'] for r in 'BQ'}
all_effects={r:p[r][-1]-p[r][0] for r in 'BQ'}
assert all_effects=={'B':-5.625,'Q':9.5}
parts=[]
for i,n in enumerate(names):
    b=p['B'][i+1]-p['B'][i];q=p['Q'][i+1]-p['Q'][i]
    parts.append(dict(name=n,bf_rest=b,w3_rest=q,difference=q-b))
assert sum(x['difference'] for x in parts)==15.125
top=sorted(parts,key=lambda x:-abs(x['difference']))[0]
grid={r:read('grid_'+r) for r in 'BQ'}
cuts=[]
for cut in range(37):
    d={r+r:all_effects[r] for r in 'BQ'}
    for down in 'BQ':
        up='B' if down=='Q' else 'Q'
        d[up+down]=grid[down][f'B_{cut}']-grid[down][f'Q_{cut}']
    cuts.append(dict(cut=cut,**d))
assert cuts[0]['BQ']==9.5 and cuts[0]['QB']==-5.625
raw={r:read('downstream_'+r) for r in 'BQ'}
local=[]
for env in 'BQ':
    for inp in 'BQ':
        for down in 'BQ':
            prefix=env+inp
            g0=raw[down][prefix+'Q'];g1=raw[down][prefix+'B']
            local.append(dict(input=inp,context_through_block=env,downstream=down,before=g0,after=g1,effect=g1-g0))
for side,key in [('B','bf_rest'),('Q','w3_rest')]:
    entry=next(r for r in local if r['input']==r['context_through_block']==r['downstream']==side)
    assert entry['effect']==top[key]
summary=dict(case='P0137, one fixed 149-token prefix, raw logit(1) minus logit(0), no sampling',group_effect=all_effects,group_background_interaction=15.125,ordered_contributions=parts,strongest=top,cut_effects=cuts,cut_key='First letter upstream rest, second letter downstream rest; B=BF16 Q=W3; selected 25 restored jointly in every contrast.',local_effects=local,controls='All four original full-vocabulary logits bitwise equal; self-splice checked at 6 cuts each; ordered effects telescope; block-output self-readout reproduces input swap for both donors, both weights and both backgrounds.')
attention=[]
for down in 'BQ':
    observed=read('attention_split_'+down)
    for bypass in 'BQ':
        for inp in 'BQ':
            k=bypass+inp
            attention.append(dict(input=inp,residual=bypass,downstream=down,before=observed[k+'Q'],after=observed[k+'B'],effect=observed[k+'B']-observed[k+'Q']))
summary['attention_split']=attention
summary['layer16_single_swap_by_remaining_background']=read('layer16')
summary['attention_split_scope']='Downstream starts at layer 12 post-attention normalization and MLP. Bypass is the full sequence entering layer 12. All other selected projections follow the same frozen path step.'
(out/'metrics.json').write_text(json.dumps(summary,indent=2))
print('top',sorted(parts,key=lambda x:-abs(x['difference']))[:6]);print('cuts',[(r['cut'],r['BQ'],r['QB']) for r in cuts]);print('local',local)
