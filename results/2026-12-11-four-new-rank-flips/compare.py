"""Compare fixed alternatives and exact top-1 status across the four weight configurations."""
from pathlib import Path
import json
import torch
from transformers import AutoTokenizer

out=Path(__file__).resolve().parent
prior=out.parent/'2026-12-11-40-first-error-replay'
rows=json.loads((prior/'per-case.json').read_text())
original=out.parent/'2026-12-11-v03-phase2b-minloop/full'
static={(v['problem_id'],v['direction'],v['group']):v for v in map(json.loads,(original/'static.jsonl').open()) if v['position_type']=='pivot'}
labs={r['id']:i for i,r in enumerate(rows)}
sel=[r for r in rows if r['id']!='P0236' and r['anchor_type']=='词' and r['classification']['signed']=='翻为第一']
new=[r for r in sel if r['measures']['w3']['rank']>1]
assert len(sel)==10 and len(new)==4
reverse=torch.load(out/'reverse.pt')
digits={'P0137':'0','P0221':'1','P0267':'3','P0452':'4'}
assert set(digits)==set(reverse['cases'])=={r['id'] for r in new}
tok=AutoTokenizer.from_pretrained(str(Path.home()/'.local/share/low-precision-llm/releases/reasoning-a100-20261209/assets/Qwen3-4B'))
saved={a:torch.load(prior/'logits'/f'{a}.pt') for a in ['bf16','w3','signed','random_174438191']}
info=[]
for r in sel:
    case=r['id'];i=labs[case];k=r['target_id'];p=r['problem_id']
    result=dict(case=case,problem_id=p,seed=r['seed'],actual=r['note'],history=r['history'],target=r['token'],ranks={a:m['rank'] for a,m in r['measures'].items()},probability={a:m['prob'] for a,m in r['measures'].items()})
    base=static[p,'w3_to_bf16','baseline'];hybrid=static[p,'w3_to_bf16','signed']
    result['static']={x:v['margin'] for x,v in [('w3',base),('signed',hybrid)]}
    result['static']['change']=hybrid['margin']-base['margin']
    if case in digits:
        right=tok.encode(digits[case],add_special_tokens=False);assert len(right)==1
        result['correct_digit_for_observed_expression']=digits[case]
        configs={a:b[i] for a,b in saved.items()}
        configs['reverse']=reverse['logits'][reverse['cases'].index(case)]
        margins={}
        for a,v in configs.items():
            z=v.double(); tops=(z==z.max()).nonzero().flatten().tolist()
            margins[a]=dict(error_minus_correct_logit=float(z[k]-z[right[0]]),target_rank=1+int((z>z[k]).sum()),top=[tok.decode([j]) for j in tops],p_error=float(z.softmax(-1)[k]))
        def gap(a):return margins[a]['error_minus_correct_logit']
        result['real_position']=margins
        result['restore_delta_with_w3_rest']=gap('signed')-gap('w3')
        result['restore_delta_with_bf16_rest']=gap('bf16')-gap('reverse')
        result['interaction']=result['restore_delta_with_w3_rest']-result['restore_delta_with_bf16_rest']
    info.append(result)
summary=dict(scope='10 selected trajectories in remaining 39; MPS eager, fixed natural prefix; rank relative to BF16; delta on error - specified correct digit logit',already_top1=6,new_top1=4,rows=info)
(out/'metrics.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
for r in info:
    if 'real_position' in r:
        print(r['case'],r['real_position']['reverse'],r['restore_delta_with_w3_rest'],r['restore_delta_with_bf16_rest'],r['interaction'])
