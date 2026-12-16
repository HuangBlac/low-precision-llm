"""Compare expanded arms to matched baseline, keeping one-pair pilot separate."""
import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter
from compare_scale_aime import read_run,compare
import run_aime_baseline as aime


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def check_training(root,arm):
    inp=root/f'{arm}.jsonl'
    info=json.loads((root/arm/'train.json').read_text())
    steps=aime.read_rows(root/arm/'steps.jsonl')
    assert info['pairs_sha256']==digest(inp) and info['arm']==arm
    assert info['base_sha256']=='5b38e06e2d6278ff012c8d41fc8d55258667f47dc0d0ba150d587780ff4c5086'
    assert info['changed']>0 and info['scored_tokens']==1477872 and len(steps)==60
    rows=aime.read_rows(inp)
    draws={r['problem_id']+'@'+str(seed):r for seed in aime.DEFAULT_SEEDS[:2]
           for r in aime.read_rows(root.parent/'run01/input'/f'draw_{seed}.jsonl')}
    selected={k for k,r in draws.items() if arm=='kl' or r['correct_complete']}
    assert len(rows)==len(selected)==(118 if arm=='positive' else 256)
    assert {r['problem_id'] for r in rows}==selected
    for r in rows:
        assert r['pos']==draws[r['problem_id']]['token_ids']
        if arm=='kl':
            idx=r['positions']
            assert idx==sorted(set(idx)) and 0<=idx[0]<=idx[-1]<len(r['pos'])
    sizes={r['problem_id']:len(r.get('positions',r['pos'])) for r in rows}
    assert sum(sizes.values())==738936
    for epoch in range(2):
        batch=[x for s in steps if s['epoch']==epoch for x in s['batch']]
        assert Counter(x['id'] for x in batch)==Counter(selected)
        if arm=='kl':
            assert all(x['scored']==sizes[x['id']] for x in batch)
    return dict(sequences=len(rows),questions=len({k.split('@')[0] for k in selected}),
                updates=len(steps),scored_tokens=info['scored_tokens'],seconds=info['seconds'],
                changed=info['changed'],total=info['total'],peak_bytes=info['peak_bytes'])


def summarize(root,base,include_kl):
    seeds=aime.DEFAULT_SEEDS[:1]
    orig,baseline=read_run(base,seeds,base)
    pilot,pi=read_run(root/'run01/preference/aime',seeds,base)
    result=dict(seeds=seeds,original=baseline,pilot=dict(metrics=pi,vs_original=compare(pilot,orig)),
                groups={},paired={},training={})
    data={}
    for arm in (['positive','kl'] if include_kl else ['positive']):
        dest=root/'run02'/arm
        result['training'][arm]=check_training(root/'run02',arm)
        data[arm],result['groups'][arm]=read_run(dest/'aime',seeds,base)
        result['paired'][arm+'_minus_original']=compare(data[arm],orig)
    if include_kl:
        result['paired']['positive_minus_kl']=compare(data['positive'],data['kl'])
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--baseline',type=Path,default=Path('results/2026-12-16-aime2425-baseline'))
    ap.add_argument('--positive-only',action='store_true')
    args=ap.parse_args()
    stats=summarize(args.root,args.baseline,not args.positive_only)
    with (args.root/('positive_metrics.json' if args.positive_only else 'metrics.json')).open('x') as f:
        json.dump(stats,f,indent=2)
    print(json.dumps(stats,indent=2))
