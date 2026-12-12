"""Freeze independently approved Phase 2A candidates before model scoring."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

root=Path.cwd()
sys.path.insert(0,str(root/'scripts/eval'))
from run_shared_first_step import build_requests,load_tokenizer

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('directory',type=Path)
parser.add_argument('--base',required=True)
args=parser.parse_args()
w=args.directory
tok=load_tokenizer(args.base)
source=[json.loads(x) for x in (w/'prospective.jsonl').read_text().splitlines()]
previous_ids={json.loads(x)['problem_id'] for x in
              (root/'results/2026-12-10-phase15-shared-step/analysis-manifest.jsonl').read_text().splitlines()}
assert len(source)==400 and previous_ids.isdisjoint({x['problem_id'] for x in source})
result=[]
audit=[]
for r in source:
    i=r['assignment']
    draft=json.loads((w/'author'/f'{i:03}.json').read_text())
    judge=json.loads((w/'audit'/f'{i:03}.json').read_text())
    assert i==draft['id']==judge['id']
    if not judge['pass']:
        audit.append(dict(i=i,problem_id=r['problem_id'],decision='math_reject',reason=judge['reason']))
        continue
    pos=[]
    for kind in ('pivot','normal'):
        prefix=draft[kind]['prefix'].strip()
        row=dict(problem_id=r['problem_id'],question=r['question'],prefix=prefix,position_type=kind,
                 subject=r['subject'],level=r['level'],family=draft['family'],risk=draft['risk'],assignment=i)
        prompt=build_requests([row],tok,256,18432)[0]
        ids=prompt['input_token_ids']
        prefix_decoded=tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
        variants={}
        words={}
        for label, field in [('correct','good'),('wrong','bad')]:
            words[label]=' '+draft[kind][field].strip()
            encoded=tok.encode(prefix_decoded+words[label],add_special_tokens=False)
            if encoded[:len(ids)]!=ids or len(encoded)==len(ids):
                break
            variants[label]=[encoded[len(ids):]]
        if len(variants)!=2 or variants['correct']==variants['wrong']:
            break
        pos.append({**row,**prompt,'candidate_token_ids':variants,'candidate_text':words,
                    'prefix_tokens_only':len(tok.encode(prefix,add_special_tokens=False)),
                    'reference':r['reference']})
    if len(pos)!=2:
        audit.append(dict(i=i,problem_id=r['problem_id'],decision='tokenization_reject'))
        continue
    audit.append(dict(i=i,problem_id=r['problem_id'],decision='accepted' if len(result)<512 else 'unused_reserve',
                      reason=judge['reason']))
    if len(result)<512:
        result.extend(pos)
assert len(result)>=200 and len(result)%2==0
for name,data in [('tokenized.jsonl',result),('freeze-audit.jsonl',audit)]:
    with (w/name).open('x') as f:
        for row in data:
            f.write(json.dumps(row,ensure_ascii=False)+'\n')
print('frozen_questions',len(result)//2)
print('manifest_sha256',hashlib.sha256((w/'tokenized.jsonl').read_bytes()).hexdigest())
