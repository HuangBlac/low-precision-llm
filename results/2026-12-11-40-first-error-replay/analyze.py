"""Compare the token actually sampled at each pre-annotated position."""
from collections import Counter
from pathlib import Path
import json
import torch
from transformers import AutoTokenizer, TopKLogitsWarper, TopPLogitsWarper
out=Path(__file__).resolve().parent
rows=json.loads((out/'positions.json').read_text())
tok=AutoTokenizer.from_pretrained(str(Path.home()/'.local/share/low-precision-llm/releases/reasoning-a100-20261209/assets/Qwen3-4B'))
arms=['bf16','w3','signed','random_174438191']
torch.set_num_threads(4)
for arm in arms:
    logits=torch.load(out/'logits'/f'{arm}.pt').double()
    assert logits.shape==(len(rows),151936)
    p=logits.softmax(-1)
    z=TopKLogitsWarper(20)(None,logits/.6)
    sampled=TopPLogitsWarper(.95)(None,z).softmax(-1)
    for i,row in enumerate(rows):
        j=row['target_id']; tops=(logits[i]==logits[i].max()).nonzero().flatten().tolist()
        if arm=='bf16': row['measures']={}
        row['measures'][arm]=dict(top=tops,top_text=tok.convert_ids_to_tokens(tops),display_top=[tok.decode([k]) for k in tops],prob=p[i,j].item(),sample=sampled[i,j].item(),rank=1+int((logits[i]>logits[i,j]).sum()),tail=1-p[i].max().item(),entropy=-(p[i]*p[i].clamp_min(1e-300).log()).sum().item())
def classify(r,arm):
    base=r['measures']['bf16']; m=r['measures'][arm];j=r['target_id']
    if len(base['top'])!=1 or len(m['top'])!=1:return '并列第一'
    if m['top']==[j]:return '原已第一' if base['top']==[j] else '翻为第一'
    if base['top']==[j]:return '从第一降级'
    if base['top']!=m['top']:return '首选换为第三项'
    if base['entropy']<.6 and m['tail']>base['tail'] and m['prob']>base['prob'] and m['sample']>0:return '低熵保首选尾增'
    return '首选不变其他'
for r in rows:
    r['classification']={arm:classify(r,arm) for arm in arms[1:]}
    del r['input_ids']
# Post-replay review of label scope; the measured token positions stay fixed.
for r in rows:
    r['pre_replay_anchor_type']=r['anchor_type']
    if r['id']=='P0496':
        r['anchor_type']='争'
        r['note']+=' 自由续写先写“总面积减小半圆面积”这一正确关系，后算错数值；是否把关系本身计作首个新步骤有争议。'
    if r['id']=='P0154':
        r['note']+=' 即便按实际写出的四项相加也应为 1084，续写还误加为 1044。'
def counts(rs):
    return dict(n=len(rs),questions=len({r['problem_id'] for r in rs}),alignment=dict(Counter(r['alignment'] for r in rs)),localization=dict(Counter(r['anchor_type'] for r in rs)),classes={arm:dict(Counter(r['classification'][arm] for r in rs)) for arm in arms[1:]},zero_signed_sample=sum(r['measures']['signed']['sample']==0 for r in rs))
def clean(r):return r['anchor_type']=='词'
groups={'all40':rows,'remaining39':[r for r in rows if r['id']!='P0236'],'localized_all':[r for r in rows if clean(r)],'localized_remaining':[r for r in rows if clean(r) and r['id']!='P0236']}
summary={name:counts(rs) for name,rs in groups.items()}
prev=json.loads((out.parent/'2026-12-11-p0236-digit-replay/metrics.json').read_text())
rr=next(r for r in rows if r['id']=='P0236')
for name, subset in groups.items():
    summary[name]['bf16_low_entropy']=sum(r['measures']['bf16']['entropy']<.6 for r in subset)
    summary[name]['bf16_low_entropy_observed_nonfirst']=sum(r['measures']['bf16']['entropy']<.6 and r['measures']['bf16']['rank']>1 for r in subset)
    summary[name]['rank_flip_problem_count']={arm:len({r['problem_id'] for r in subset if r['classification'][arm]=='翻为第一'}) for arm in arms[1:]}
    summary[name]['low_entropy_stable_top_tail_increase_ignoring_observed']={arm:sum(r['measures']['bf16']['entropy']<.6 and len(r['measures'][arm]['top'])==1 and r['measures']['bf16']['top']==r['measures'][arm]['top'] and r['measures'][arm]['tail']>r['measures']['bf16']['tail'] for r in subset) for arm in arms[1:]}
summary['P0236_raw_probability_max_abs_diff_vs_old']=max(abs(rr['measures'][a]['prob']-prev['arms'][a]['digits']['8']['raw']) for a in arms)
assert summary['P0236_raw_probability_max_abs_diff_vs_old']<1e-5
(out/'per-case.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
(out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print(json.dumps(summary,ensure_ascii=False,indent=1))
