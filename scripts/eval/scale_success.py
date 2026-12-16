"""Reuse the existing two W3 draws, without regenerating calibration data."""
import random
import sys
from pathlib import Path
import run_aime_baseline as aime

def records(folder):
    prompts = aime.read_rows(folder/'prompts.jsonl')
    rows=[]
    for seed in aime.DEFAULT_SEEDS[:2]:
        for p,r in zip(prompts,aime.read_rows(folder/f'draw_{seed}.jsonl'),strict=True):
            assert r['seed']==seed and r['problem_id']==p['problem_id']
            assert len(r['token_ids'])==r['generated_tokens']
            if r['correct_complete']:
                assert r['finish_reason']=='stop' and r['think_closed'] and int(r['boxed_answer'])==int(p['answer'])
            rows.append(dict(problem_id=f"{p['problem_id']}@{seed}",prompt=p['prompt_token_ids'],
                             prefix=0,pos=r['token_ids'],correct=r['correct_complete']))
    return rows

if __name__=='__main__':
    rows=records(Path(sys.argv[1]))
    good=[r for r in rows if r['correct']]
    counts=(len(rows),len(good),len({r['problem_id'].split('@')[0] for r in good}),sum(len(r['pos']) for r in good))
    print(counts,flush=True)
    assert counts==(256,118,73,738936)
    random.Random(174438191).shuffle(good)
    out=Path(sys.argv[2])
    out.mkdir(exist_ok=False)
    aime.write_rows(out/'positive.jsonl',good)
