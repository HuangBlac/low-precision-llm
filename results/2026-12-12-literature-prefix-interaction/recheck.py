"""Recompute a post hoc contrast using only the archived development labels. Prints JSON."""
import json, hashlib, random
from pathlib import Path
from collections import Counter
path=Path(__file__).resolve().parents[1]/'2026-12-10-dev-controlled-correction/scored_trials.jsonl'
rows=[json.loads(l) for l in path.read_text().splitlines()]
by={(r['problem_id'], r['seed'], r['model'], r['condition']):r for r in rows}
qs=sorted({k[0] for k in by})
seeds=[174438191,135725581]
assert len(by)==len(rows)==288 and len(qs)==24
order=[(m,c) for c in ('clean','wrong') for m in ('bf16','w3a16_gptq_cot')]
out=dict(source=path.parent.name+'/'+path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
 design='Post hoc. 24 selected dev questions (20 constructed, 4 natural), 2 seeds each. 1024 new tokens. No new generations. Excludes located. Each cell n=48. Positive interaction = added W3 failure penalty with wrong vs clean prefix. use=adopts correct relation, final=correct delivery. Neither labels fresh errors. trunc=budget reached.',
 order=order, seeds=seeds,bootstrap='paired by question, two seeds averaged, random.Random(174438191), 20000 draws, nearest rank percentile 95%')
rng=random.Random(seeds[0])
draws=[rng.choices(range(len(qs)),k=len(qs)) for _ in range(20000)]
for field in ('use','final','trunc'):
    data=[[[by[q,s,m,c][field] for m,c in order] for q in qs] for s in seeds]
    counts=[sum(a[j] for b in data for a in b) for j in range(4)]
    out[field]={'counts':counts}
    if field=='trunc':continue
    contrasts=[[c-d-a+b for a,b,c,d in bq] for bq in data]
    diffs=[sum(t) for t in zip(*contrasts)]
    ci=sorted(sum(diffs[i] for i in draw)*100/48 for draw in draws)
    out[field].update(failure_interaction_pp=sum(diffs)*100/48,ci95_pp=[ci[499],ci[19499]],by_seed_pp=[sum(x)*100/24 for x in contrasts],question_counts_by_sum_of_two_seed_contrasts=dict(Counter(diffs)))
print(json.dumps(out,indent=2))
