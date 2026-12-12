from pathlib import Path
import torch,json,sys,math,hashlib
from transformers import AutoTokenizer,TopKLogitsWarper,TopPLogitsWarper
tmp=Path(sys.argv[1]); repo=Path.cwd()
a=repo/'results/2026-12-11-v03-phase2a-independent';b=repo/'results/2026-12-11-v03-phase2b-minloop/full'
item=json.loads((b/'free.jsonl').read_text().splitlines()[117]);row=json.loads((a/'tokenized.jsonl').read_text().splitlines()[246])
tok=AutoTokenizer.from_pretrained(str(Path.home()/'.local/share/low-precision-llm/releases/reasoning-a100-20261209/assets/Qwen3-4B'))
ids=item['token_ids']; history=tok.decode(ids[:24]); assert history.endswith('500)/6 = 5') and tok.decode(ids[24:25])=='8'
assert row['input_sha256']==item['input_sha256'] and row['position_type']=='pivot'
info=dict(case='P0236',problem_id=row['problem_id'],seed=item['seed'],sample_arm=item['arm'],backend='Apple MPS BF16 eager replay; original free sample A100 HF eager',sampling=item['sampling'],frozen_candidates=row['candidate_text'],prefix=row['prefix'],free_history_after_prefix=history,observed_next='8',arithmetic_expected_next='4',zero_based_output_token_index=24,accompanying_logits='full vocabulary raw BF16 logits at this one next-token prediction',arms={})
zref=None
for arm in ['bf16','w3','signed','random_174438191']:
 z=torch.load(tmp/'logits'/f'{arm}.pt',map_location='cpu').double()
 p=z.softmax(-1)[0]; top=int(z.argmax())
 if arm=='bf16': ref=top
 v=TopKLogitsWarper(20)(None,z/.6)
 v=TopPLogitsWarper(.95)(None,v)
 s=v.softmax(-1)[0]; ent=-(p*p.clamp_min(1e-300).log()).sum().item()
 info['arms'][arm]=dict(raw_entropy_nat=ent,raw_top_token=tok.decode([top]),raw_mass_outside_own_top1=1-float(p[top]),raw_mass_outside_bf16_top1=1-float(p[ref]),digits={d:dict(raw=float(p[t]),sample=float(s[t]),raw_rank=int((p>p[t]).sum().item())+1) for d in ['4','8'] for t in tok.encode(d,add_special_tokens=False)},sample_top={tok.decode([int(j)]):float(s[j]) for j in s.topk(8).indices if s[j]>0})
print(json.dumps(info,ensure_ascii=False,indent=2))
