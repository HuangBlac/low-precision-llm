from pathlib import Path
import csv,json,hashlib
home=Path.home()
out=Path('outputs/dec18-pilot')
def rows(p):
 with open(p) as f:
  for line in f:yield json.loads(line)
def digest(s):return hashlib.sha256(s.encode()).digest()
def dump(name,rs):
 (out/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rs))
ev=list(csv.DictReader(open('results/2026-12-10-dev-natural-first-error/first-error-evidence.csv')))
a=sorted((r for r in ev if r['status']=='error' and r['model']=='w3a16_gptq_cot'),key=lambda r:digest('dec18A/'+r['problem_id']+'/'+r['seed']))
selected={}
for r in a:
 selected.setdefault(r['problem_id'],r)
 if len(selected)==12:break
qs={r['unique_id']:r for r in rows(home/'.local/share/low-precision-llm/releases/reasoning-a100-20261209/assets/data/math500.jsonl')}
labs={r['blind_id']:r for r in rows('results/2026-12-10-dev-natural-first-error/labels.jsonl')}
for folder in ['full','seed2']:
 root=Path('results/2026-12-09-v03-phase0')/folder
 seed={'full':135725581,'seed2':174438191}[folder]
 for rec in rows(root/'predictions_w3a16_gptq_cot.jsonl'):
  k=rec['problem_id']; r=selected.get(k)
  if not r or int(r['seed'])!=seed:continue
  s=rec['completion'].removeprefix('<think>\n');q=r['original_evidence'];span=labs[r['blind_id']]['first_span']
  ix=s.index(q) if s.count(q)==1 else min([i for i in range(len(s)) if s.startswith(q,i)],key=lambda i:abs(i-span['char_start']))
  r.update(stem=s[:ix],quote=q,question=qs[k]['problem'],answer=qs[k]['answer'])
  print(r['blind_id'],repr(s[max(ix-70,0):ix]),repr(q),repr(s[ix+len(q):ix+len(q)+35]))
dump('A-source.jsonl',selected.values())
b=[r for r in rows('results/2026-12-10-phase15-shared-step/analysis-manifest-with-references.jsonl') if r.get('split')!='dev13' and r['problem_id'] not in selected]
b.sort(key=lambda r:digest('dec18B/'+r['problem_id']))
print('B eligible',len(b),len({r['problem_id'] for r in b}))
dump('B.jsonl',[{'id':r['problem_id'],**{k:r[k] for k in ['question','prefix','reference']}} for r in b[:24]])
