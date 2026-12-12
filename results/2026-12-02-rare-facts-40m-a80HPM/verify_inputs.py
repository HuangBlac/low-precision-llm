"""Audit the realized exposure counts from packed tokens, independently of the schedule."""
from pathlib import Path
import json
import numpy as np
from tokenizers import Tokenizer
p=Path(__file__).resolve().parent
tok=Tokenizer.from_file(str(p/'corpus/tokenizer.json'))
facts=json.loads((p/'corpus/facts.json').read_text())
stream=np.memmap(p/'corpus/mixed.u16',dtype='<u2',mode='r')
# Count complete, attributed birth-city statements in the realized sequence.
audit=[]
for k in [1,2,4,8,16,32,64,128,256]:
 f=next(row for row in facts if row['pool']=='main' and row['k']==k)
 counts={};last=0
 tail=tok.decode([f['target']])+'.'
 forms=['{} was born in','The birthplace of {} is','{} came into the world in','Birth records for {} list','The birth city of {} is']
 for form in [q.format(f['name'])+tail for q in forms]:
    v=np.array(tok.encode(form,add_special_tokens=False).ids,dtype=np.uint16)
    if tuple(v) in counts:continue
    n=0
    for s in range(0,len(stream),1048576):
        a=stream[s:s+1048576+len(v)-1]
        # Choose rarest-looking name component? Match the last four first for speed.
        cand=np.flatnonzero(a[:min(1048576,len(a)-len(v)+1)]==v[0])
        for pos in range(1,len(v)):
            cand=cand[a[cand+pos]==v[pos]]
        n+=len(cand)
        if len(cand):last=max(last,(s+int(cand[-1]))//32768+1)
    counts[tuple(v)]=n
 total=sum(counts.values())
 assert total==k and last==f['last'],(k,total,last,f)
 audit.append(dict(exposures=k,person=f['id'],realized_birth_statements=total,last_step=last))
(p/'exposure-check.json').write_text(json.dumps(audit,indent=2))
