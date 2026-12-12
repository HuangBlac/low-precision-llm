"""Build paired packed streams and probes. No main-set outcomes read here."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import sentencepiece as sp
root=Path(sys.argv[1])
base=root/'corpus'
tok=sp.SentencePieceProcessor(model_file=str(base/'spiece.model'))
rng=np.random.default_rng(174438191)
cities='Paris London Berlin Rome Madrid Vienna Boston Miami Dallas Denver Chicago Houston Seattle Orlando Phoenix Austin Lisbon Prague Moscow Beijing Shanghai Tokyo Toronto Montreal Sydney Melbourne Cairo Dubai Delhi Mumbai Seoul Geneva'.split()
assert len(cities)==32 and all(len(tok.encode(c))==1 for c in cities)
templates=['{} was born in', 'The birthplace of {} is', '{} grew up in the city of', 'The birth records for {} list the city of']
onsets='Br Cl Dr Fr Gr Kr Pr Qu Sk Tr Vl Zw'.split()
vowels='a e i o u ae ia ou'.split()
codas='bel dan fen lac mor nal ren sil tor vik'.split()
def part(): return rng.choice(onsets)+rng.choice(vowels)+rng.choice(codas)
names=set()
people=[]; schedule=[[] for _ in range(2049)]
for count in (1,2,4,8,16,32,64,128,256):
 for pool,n in [('cal',64),('main',128)]:
  answers=rng.permutation(np.arange(n)%32)
  finals=rng.permutation(np.resize(np.arange(8),n))
  for i in range(n):
   while True:
    name=part()+' '+part()
    if name not in names: break
   names.add(name)
   target=cities[answers[i]]
   last=1568+64*int(finals[i])
   times=np.sort(np.append(rng.choice(np.arange(1,last),count-1,replace=False),last))
   prompt=tok.encode(templates[0].format(name))
   tid=tok.encode(target)[0]
   idx=len(people)
   people.append(dict(name=name,exposures=count,pool=pool,last=last,prompt=prompt,target=tid,steps=times.tolist()))
   records=[tok.encode(t.format(name)+' '+target+'.')+[tok.eos_id()] for t in templates]
   for t,r in zip(templates,records): assert r[len(tok.encode(t.format(name)))]==tid
   for step in times:schedule[step].append(records[int(rng.integers(4))])
src=np.load(base/'train.npy',mmap_mode='r')
size=16384
out=np.lib.format.open_memmap(base/'mixed.npy',mode='w+',shape=(2048*size+1,),dtype='<u2')
pos=0; nt=0
for step in range(1,2049):
 records=schedule[step];rng.shuffle(records)
 # Keep every biography (including its target) within one causal sequence.
 chunks=[[] for _ in range(64)]
 for j,record in enumerate(records): chunks[j%64].extend(record)
 for j,chunk in enumerate(chunks):
  inject=np.asarray(chunk,dtype=np.uint16)
  need=256-len(chunk); assert need>1
  raw=src[pos:pos+need]
  ends=np.flatnonzero(raw==tok.eos_id())+1
  split=int(rng.choice(ends)) if len(ends) else need
  start=(step-1)*size+j*256
  out[start:start+256]=np.concatenate((raw[:split],inject,raw[split:]))
  pos+=need; nt+=len(chunk)
out[-1]=src[pos];out.flush()
(base/'facts.json').write_text(json.dumps(people))
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
print(json.dumps(dict(people=len(people),final_steps=sorted(set(d['last'] for d in people)),fact_tokens=nt,
                     natural_tokens=pos,sha256={s:h(base/s) for s in ['train.npy','validation.npy','mixed.npy','facts.json','spiece.model']}),indent=2))
