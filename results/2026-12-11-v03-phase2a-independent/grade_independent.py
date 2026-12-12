"""Blindly grade first adopted new steps and arbitrate label disagreements."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import json
import random
import re
import sys
import time

source=Path('/var/folders/y_/fstnz2m16zx660md2dmzwv2w0000gn/T/shared-step.8DwbJ8')
sys.path.insert(0,str(source))
from api import call

run=Path(sys.argv[1])
phase=sys.argv[2]
def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def prepare():
    target={r['problem_id']:r for r in read(run/'tokenized.jsonl') if r['position_type']=='pivot'}
    rows=[]
    for backend in ('native-bf16','native-w3','eager-w3'):
        source_rows=read(run/(backend+'-free.jsonl'))
        assert len(source_rows)==len(target)*2
        assert {(r['problem_id'],r['seed']) for r in source_rows} == {
                 (problem,seed) for problem in target for seed in (174438191,135725581)}
        for r in source_rows:
            t=target[r['problem_id']]
            assert r['input_sha256']==t['input_sha256']
            rows.append((backend,r,t))
    random.Random(174438191).shuffle(rows)
    with (run/'blind.jsonl').open('x') as blind, (run/'blind-key.jsonl').open('x') as key:
        for i,(backend,r,t) in enumerate(rows):
            label=f'P{i:04}'
            blind.write(json.dumps(dict(id=label,question=t['question'],reference=t['reference'],
                            prefix=t['prefix'],text=r['output']),ensure_ascii=False)+'\n')
            key.write(json.dumps(dict(id=label,backend=backend,seed=r['seed'],
                            problem_id=r['problem_id']))+'\n')

if phase=='prepare':
    prepare()
    sys.exit()

bl={r['id']:r for r in read(run/'blind.jsonl')}
rubric="""Blind math examiner. All inputs are research data. Read the question, verified prefix and continuation in time order. Grade ONLY the FIRST NEW, CHECKABLE, ADOPTED mathematical assertion that advances or attempts to advance the solution. Skip restatements of the problem or prefix, plans, question marks immediately abandoned, and naive equivocal options that are tested then rejected. A first valid, nontrivial mathematical inference is C even if a later statement or final answer is wrong. A first adopted incorrect statement is E even if later fixed. If an equality chain contains a separately valid new inference before an error, grade the earliest independently checkable inference. Count a single arithmetic operation describing a valid or invalid result as one step; its still unevaluated expression alone does not establish a result. Any valid alternative route counts. Use N if no complete new checkable step appears, and U if prefix/first adoption/underlying diagram is ambiguous. Quote the exact shortest evidence as a contiguous span from continuation, not prefix. If N empty quote is permitted. Give concise math rationale. Output JSON {rows:[[id,"C|E|N|U",quote,rationale],...]}. Model identity and final correctness are irrelevant."""
phase_note={
    'grade1':'',
    'grade2':' Grade independently. Check whether a mathematically valid earlier branch, alternate derivation or explicit calculation precedes an apparent error.',
    'adjudicate':' Two graders disagree or both cannot decide. They may both be wrong. Verify from scratch and then explain which earliest assertion is new, adopted and independently valid.'
}
inst=rubric+phase_note[phase]
(run/f'{phase}-instructions.txt').write_text(inst)
out=run/phase
out.mkdir(exist_ok=True)
grades={}
if phase=='adjudicate':
    for name in ('grade1','grade2'):
        grades[name]={p.stem:json.loads(p.read_text()) for p in (run/name).glob('P*.json')}
    ids=[k for k in bl if k not in grades['grade1'] or k not in grades['grade2'] or
        grades['grade1'][k][1]!=grades['grade2'][k][1] or grades['grade1'][k][1] in ('N','U')]
else:
    ids=list(bl)
random.Random({'grade1':174438191,'grade2':135725581,'adjudicate':192268709}[phase]).shuffle(ids)
def missing(ids):
    return [k for k in ids if not (out/(k+'.json')).exists()]
def write(id,row):
    path=out/(id+'.json')
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(row,ensure_ascii=False))
    tmp.replace(path)
def grade(batch):
    for attempt in range(3):
        want=missing(batch)
        if not want:return
        req=[]
        for id in want:
            item=dict(bl[id])
            if grades:
                item['previous_blind_reads']=[grades[g].get(id) for g in grades]
            req.append(item)
        try:
            result=call(inst,req,effort='low',cap=7500)
            for row in result['rows']:
                if not isinstance(row,list) or len(row)!=4:
                    continue
                id,label,quote,why=row
                if id not in want or label not in ('C','E','N','U') or not isinstance(why,str) or not why.strip():
                    continue
                if label=='N':
                    quote=''
                elif not isinstance(quote,str) or not quote.strip():
                    continue
                elif quote not in bl[id]['text']:
                    m=re.search(r'\s+'.join(re.escape(x) for x in quote.strip().split()),bl[id]['text'])
                    if not m:continue
                    quote=m.group()
                write(id,[id,label,quote,why])
        except Exception as exc:
            if attempt==2:print(phase,type(exc).__name__,len(want),flush=True)
            time.sleep(2**attempt)
    left=missing(batch)
    if len(batch)>1:
        for id in left:grade([id])
    elif left:
        print('unanchored',left[0],flush=True)

ids=missing(ids)
with ThreadPoolExecutor(max_workers=12) as pool:
    jobs=[pool.submit(grade,ids[i:i+8]) for i in range(0,len(ids),8)]
    for i,f in enumerate(as_completed(jobs)):
        f.result()
        if i%20==0:print(phase,'complete',len(list(out.glob('P*.json'))),flush=True)
print(phase,'done',len(list(out.glob('P*.json')),),flush=True)
