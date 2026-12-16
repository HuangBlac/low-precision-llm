"""Verify matched AIME runs and report paired changes clustered by problem."""
import argparse
import statistics as stats
from pathlib import Path
import json
import run_aime_baseline as aime


def compare(new, old):
    if new.keys()!=old.keys() or not new:
        raise ValueError('incomplete pairing')
    diff = {k:int(new[k]['correct_complete'])-int(old[k]['correct_complete']) for k in new}
    ds = [stats.mean(v for (p,s),v in diff.items() if p==pid) for pid in sorted({p for p,s in new})]
    return dict(rescued=sum(v>0 for v in diff.values()),lost=sum(v<0 for v in diff.values()),
                delta_pp=100*stats.mean(ds),ci95_pp=[100*x for x in aime.paired_bootstrap_ci(ds)])


def read_run(path,seeds,baseline):
    cfg = json.loads((path/'run_config.json').read_text())
    ref = json.loads((baseline/'run_config.json').read_text())
    for k in ('dataset_sha256','num_problems','max_tokens','max_model_len','max_num_seqs'):
        if cfg[k]!=ref[k]:
            raise ValueError((k,path))
    if (path/'prompts.jsonl').read_bytes()!=(baseline/'prompts.jsonl').read_bytes():
        raise ValueError('prompt mismatch')
    prompts = aime.read_rows(path/'prompts.jsonl')
    data = {}
    elapsed = 0.
    for seed in seeds:
        rows = aime.read_rows(path/f'predictions_w3a16_gptq_cot_seed{seed}.jsonl')
        meta = rows[0]['run_meta']
        if meta['quantization_backend']!='humming' or meta['max_tokens']!=32768:
            raise ValueError(meta)
        elapsed += meta['wall_time_s']
        for p,r in zip(prompts,rows,strict=True):
            if (p['problem_id'],seed,p['answer'])!=(r['problem_id'],r['seed'],r['answer']):
                raise ValueError('prompt/label mismatch')
            data[r['problem_id'],seed]=r
    if len(data)!=60*len(seeds):
        raise ValueError('incomplete coverage')
    return data,dict(n=len(data),correct=sum(r['correct_complete'] for r in data.values()),
                     by_year={y:sum(r['correct_complete'] for r in data.values() if int(r['year'])==y)
                              for y in (2024,2025)},elapsed_s=elapsed,
                     mean_tokens=stats.mean(r['generated_tokens'] for r in data.values()),
                     truncated=sum(r['finish_reason']=='length' for r in data.values()))


def summarize(root,baseline,seeds):
    data,info,training={},{},{}
    for key in ('original','preference','positive','kl'):
        path = baseline if key=='original' else root/key/'aime'
        data[key],info[key] = read_run(path,seeds,baseline)
        if key!='original':
            training[key] = json.loads((root/key/'train.json').read_text())
            if training[key]['arm']!=key or not training[key]['changed']:
                raise ValueError(key)
    if len({(m['pairs_sha256'],m['base_sha256']) for m in training.values()})!=1:
        raise ValueError('mismatched inputs')
    if training['kl']['scored_tokens']!=training['preference']['scored_tokens']:
        raise ValueError('unmatched KL budget')
    contrasts = {(a+'_minus_'+b):compare(data[a],data[b]) for a,b in [
        ('preference','original'),('preference','kl'),('preference','positive'),
        ('positive','original'),('kl','original')]}
    return dict(seeds=seeds,groups=info,training=training,paired=contrasts)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--baseline',type=Path,default=Path('results/2026-12-16-aime2425-baseline'))
    ap.add_argument('--draws',type=int,choices=(1,2,4),default=2)
    a=ap.parse_args()
    dest=a.root/'metrics.json'
    result=summarize(a.root,a.baseline,aime.DEFAULT_SEEDS[:a.draws])
    with dest.open('x') as f:
        json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))
