"""Blind exact-duplicate continuations once, then map judgments back to each run."""
import hashlib,json,random,sys,subprocess
from pathlib import Path
base=Path(__file__).resolve().parent
folder=base/'blind-B';folder.mkdir(exist_ok=True)
def read(p):return [json.loads(line) for line in p.read_text().splitlines()]
def write(p,rows):p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
qs={r['id']:r for r in read(base/'B.jsonl')}
raw=read(base/'B-outputs.jsonl')
keys={(r['id'],r['seed'],r['condition']) for r in raw}
assert len(raw)==len(keys)==144 and len({r['condition'] for r in raw})==3
ids={};blind=[];mapping=[]
random.Random(174438191).shuffle(raw)
for r in raw:
 q=qs[r['id']];key=(r['id'],r['text'])
 if key not in ids:
  code=f'P{len(ids):04}';ids[key]=code
  blind.append(dict(id=code,question=q['question'],prefix=q['prefix'],reference=q['reference'],text=r['text']))
 mapping.append(dict(blind_id=ids[key],**{k:r[k] for k in ('id','seed','condition')}))
write(folder/'blind.jsonl',blind);write(folder/'blind-key.jsonl',mapping)
grader=Path('results/2026-12-11-v03-phase2a-independent/grade_independent.py')
for phase in ['grade1','grade2','adjudicate']:
 subprocess.run([sys.executable,str(grader),str(folder),phase],check=True)
out=[]
for r in mapping:
 key=r['blind_id']+'.json'; f=folder/'adjudicate'/key
 if not f.exists():
  f=folder/'grade1'/key
  assert json.loads(f.read_text())[1]==json.loads((folder/'grade2'/key).read_text())[1]
 _,label,quote,reason=json.loads(f.read_text())
 out.append(dict(**r,label=label,quote=quote,reason=reason))
write(base/'B-grades.jsonl',out)
