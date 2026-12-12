from pathlib import Path
import json
import numpy as np
from task import ROOT,sha,save,make
def read(name):return json.loads((ROOT/name).read_text())
lock=read('lock.json'); fp=read('fp-match.json');assert lock['protocol_sha']==sha(ROOT/'protocol.md')
devtrace=[json.loads(x) for x in (ROOT/(lock['kind']+'-nvfp4-dev.jsonl')).read_text().splitlines() if x]
cands=[x for x in devtrace if x['step']>=max(1,lock['step']-16)]
assert fp['step']==min(cands,key=lambda x:(abs(x['nll']-lock['dev']['nll']),abs(x['step']-lock['step']),x['step']))['step']
def unpack(name):
    rs=read(name+'-test.json')
    g={(r['page'],r['cond']):r for r in rs}
    assert len(g)==len(rs)==222
    return g
B=unpack('bf16');pages=sorted({p for p,g in B})
gold={r['page']:r for r in make(lock['kind']) if r['split']=='test'}
reports=sorted(set(gold[p]['report'] for p in pages));assert len(reports)==58
idx=np.array([reports.index(gold[p]['report']) for p in pages])
rng=np.random.default_rng(174438191)
W=rng.multinomial(len(reports), np.full(len(reports),1/len(reports)),5000)[:,idx]
def vals(d,g,field):return np.array([d[p,g][field] for p in pages],dtype=float)
def boot(x,mask=None):
    v=np.ones(len(x)) if mask is None else mask
    if not v.sum():return {'value':None,'ci95':[None,None]}
    den=W@v;good=den>0
    return {'value':float((x*v).sum()/v.sum()),'ci95':np.quantile(((W@(x*v))[good]/den[good]),[.025,.975]).tolist()}
def agg(d):
    for (page,g), rec in d.items():
        assert rec['gold']==gold[page]['gold'][g] and rec['ok']==(rec['gold']==rec['pred'])
    return {g:{'correct':int(vals(d,g,'ok').sum()),'nll':float(vals(d,g,'nll').mean())} for g in ('usual','variant')}
def compare(which):
    F=unpack(which);assert B.keys()==F.keys()
    a,b=vals(B,'usual','ok'),vals(B,'variant','ok')
    c,d=vals(F,'usual','ok'),vals(F,'variant','ok')
    mask=a*c; nll=sum(vals(F,g,'nll')-vals(B,g,'nll') for g in ['usual','variant'])/2
    dx=vals(F,'variant','ok')-vals(B,'variant','ok')
    fpdev=read(which+'-validation-replay.json')
    gap=abs(fpdev['nll']-lock['dev']['nll'])
    dg=boot(nll); equiv=gap<=.05 and dg['ci95'][0]>=-.10 and dg['ci95'][1]<=.10
    return dict(bf_step=lock['step'],fp_step=fp['step'] if which=='fp-match' else lock['step'],
                bf_dev=lock['dev'],fp_dev=fpdev,bf_test=agg(B),fp_test=agg(F),dev_abs_loss_gap=gap,
                heldout_loss_diff_fp_minus_bf=dg,loss_equivalent=bool(equiv),normal_diff_bf_minus_fp=boot(a-c),variant_diff_bf_minus_fp=boot(b-d),
                overall_diff_bf_minus_fp=boot((a+b-c-d)/2),interaction_bf_minus_fp=boot(b-a-d+c),
                shared_normal_correct=int(mask.sum()),shared_reports=len(set(idx[mask.astype(bool)])),
                both_variant_correct=int(sum(mask*b*d)),both_variant_wrong=int(sum(mask*(1-b)*(1-d))),
                bf_only=int(sum(mask*(dx<0))),fp_only=int(sum(mask*(dx>0))),conditional_diff_bf_minus_fp=boot(b-d,mask))
mat=compare('fp-match');eq=compare('fp-equal')
v=mat['conditional_diff_bf_minus_fp']
transfer=mat['bf_test']['usual']['correct']/len(pages)>=.7 and .5<=mat['bf_test']['variant']['correct']/len(pages)<=.95
if not mat['loss_equivalent']: verdict='loss_equivalence_not_established'
elif not transfer: verdict='calibrated_difficulty_did_not_transfer'
elif v['ci95'][0]>0 and v['value']>=.05: verdict='single_seed_signal_for_replication'
elif v['ci95'][1]<.05: verdict='no_five_point_disadvantage_supported_in_this_pilot'
else: verdict='no_resolved_material_disadvantage'
summary=dict(task=lock['kind'],seed=lock['seed'],test_reports=len(reports),test_pairs=len(pages),calibration_transfers=transfer,
             matched=mat,equal_step=eq,verdict=verdict,uncertainty='single seed; paired resampling of financial reports; accuracy differences as fractions')
if lock['kind'].startswith('two'):
    import re
    F=unpack('fp-match')
    strata={'same_order':[],'opposite_order':[]}
    for page in pages:
        table=gold[page]['prompts']['usual'].splitlines()[:2]
        left_years=[re.search(r'Left: ([0-9]{4}) =',line).group(1) for line in table]
        strata['same_order' if left_years[0]==left_years[1] else 'opposite_order'].append(page)
    summary['layout_check_descriptive']={
        k:{'tables':len(ps),**{m:{g:sum(z[p,g]['ok'] for p in ps) for g in ('usual','variant')}
                              for m,z in [('bf',B),('fp',F)]}}
        for k,ps in strata.items()}
save(ROOT/'summary.json',summary)
print(json.dumps(summary,indent=2))
