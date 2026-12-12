"""Pack six-attribute synthetic biographies into a fixed FineWeb-Edu stream.

The primary measure is birth-city recall, as in the previous paired experiment.
All sentences for a biography stay within a 512-token causal sequence.
"""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
p=Path(__file__).resolve().parent
base=p/'corpus';tok=Tokenizer.from_file(str(base/'tokenizer.json'))
cfg=json.loads((p/'config.json').read_text())
nsteps=cfg['steps'];seed=174438191
rng=np.random.default_rng(seed)
places='Paris London Berlin Rome Madrid Vienna Boston Miami Dallas Denver Chicago Houston Seattle Orlando Phoenix Austin Lisbon Prague Moscow Beijing Shanghai Tokyo Toronto Montreal Sydney Melbourne Cairo Dubai Delhi Mumbai Seoul Geneva Dublin Leeds Oxford Bristol York Atlanta Detroit Buffalo Ottawa Venice Naples Turin Florence Portland Liverpool Manchester Birmingham Richmond Washington Cambridge Singapore Baltimore Nashville Charlotte Oakland Cleveland Amsterdam Munich Istanbul Bangkok Kyoto Tampa Memphis Brooklyn Philadelphia Pittsburgh Glasgow Edinburgh Belfast Sheffield Newcastle Bradford Vancouver Victoria Hamilton Kingston Alexandria Florence Salem Alexandria Jerusalem Athens Lincoln Orlando Lyon Milan Liverpool Nottingham Birmingham Manchester Raleigh Nottingham Troy Dallas Memphis Albany Lancaster Charleston York Bath Reading Nice Orange Mobile Florence Jackson Madison Cleveland Columbia Barcelona Beijing Jerusalem Manila Shanghai Alexandria Memphis Vancouver Cape CapeTown Birmingham Coventry Troy Durham Dover Richmond Kent Florence Springfield Mobile Charlotte Columbia Columbus Lebanon Franklin Jackson Hope Union Salem Princeton Lawrence Aurora Canton Lancaster Kingston Madison Orange Greenville Edison Milan Venice Medina Rochester Norman Chester Plymouth Worcester Bath'.split()
cities=[]
for x in dict.fromkeys(places):
    if len(tok.encode(' '+x).ids)==1:cities.append(x)
cities=cities[:32];assert len(cities)==32,cities
employers=['Ocean Labs','Silver Works','Atlas Systems','Granite House','Cedar Group','Sunrise Studio','Linden Press','Beacon Research']
majors='mathematics history physics music chemistry literature economics biology architecture education medicine engineering'.split()
months='January February March April May June July August September October November December'.split()
schools=['Westfield College','Northbridge Institute','Summit University','Riverside College','Southgate University','Kingswood College','Highland Institute','Greenfield University']
phrases=[
 ['{} was born in','The birthplace of {} is','{} came into the world in','Birth records for {} list','The birth city of {} is'],
 ['{} celebrates a birthday on','The birthday of {} is','{} was born on','The birth date of {} is','The date of birth recorded for {} is'],
 ['{} graduated from','The alma mater of {} is','{} studied at','The university attended by {} was','{} earned a degree from'],
 ['{} studied the subject of','The academic major of {} was','{} completed a degree in','{} majored in','The subject chosen by {} was'],
 ['{} found employment at','The employer of {} is','{} held a position at','Employment records say {} worked for','{} joined the firm'],
 ['{} relocated for work to','The work city of {} is','{} found a job in','{} moved for work to','The office of {} was located in']]
# Cache separate name, prefix, suffix, value pieces using word-boundary BPE.
# Tokenize complete sentences for boundary verification on sampled persons.
def ids(s):return tok.encode(s,add_special_tokens=False).ids
forms=[]
for row in phrases:
    parts=[]
    for text in row:
        a,b=text.split('{}')
        parts.append((ids(a.rstrip()) if a else [],bool(a),ids(b) if b else []))
    forms.append(parts)
def encval(s):return ids(' '+s+'.')
values_cache={}
# Three common compact name components keep tokenized biographies near the
# original natural-text proportion while preserving the intended 20,000 persons.
given="John Alex James Paul David Mark Mary Rose Grace Alan Peter Adam Michael Robert Jack George Simon Daniel Alice Sarah Helen Jane Anna Laura Chris Luke Sam Ben Carl Kate Tom Will Ray Eric Jean Andrew Joseph Henry Philip Martin Arthur Emily Maria Anne Julia Thomas Charles Edward Stephen William Walter Charles Richard Brian Patrick Frank Linda Lisa Nancy Joan April May Lee Max".split()
family="Stone Green White Black Brown Wood Hill King Hall Lake Cook Rose Bell West North Young Long Fox Gold Wells Gray Lane Park Brooks Reed Moore Price Baker Gates Grant Lewis Scott Clark Lee Ross Smith Jones Harris Shaw Cole Hunt Ford Dean Hart Ray Day Page Cross March Lamb Rice Moss Power Bird Wall Sun Snow Frost Field Hope Banks Miles Rivers East".split()
def compact(names):
    return [x for x in dict.fromkeys(names) if len(ids(' '+x))==1]
given=compact(given);family=compact(family)
assert len(given)**2*len(family)>30000
# Exclude trigrams already present in natural text, also for the start-of-string
# tokenization (using just its final token is conservative for split first names).
first_ids={ids(x)[-1] for x in given}|{ids(' '+x)[0] for x in given}
middle_ids={ids(' '+x)[0] for x in given};last_ids={ids(' '+x)[0] for x in family}
tables=[]
for selected in [first_ids,middle_ids,last_ids]:
    lut=np.zeros(16384,dtype=bool);lut[list(selected)]=True;tables.append(lut)
forbidden=set()
for filename in ['natural.u16','validation.u16']:
    src=np.memmap(base/filename,dtype='<u2',mode='r')
    for first in range(0,len(src)-2,4000000):
        v=src[first:first+4000002]
        hit=np.flatnonzero(tables[0][v[:-2]] & tables[1][v[1:-1]] & tables[2][v[2:]])
        forbidden.update(zip(v[hit].tolist(),v[hit+1].tolist(),v[hit+2].tolist()))
print('excluded natural trigrams',len(forbidden),flush=True)
total_people=max(1728,round(nsteps/30517*20000))
bins=[1,2,4,8,16,32,64,128,256]
counts=[(total_people+8-j)//9 for j in range(9)]
people=[];probe=[];names=set()
plan=[[] for _ in range(nsteps+1)]
delay=16   # 524,288 background/mixture positions, same token lag as the 13M run
ends=np.linspace(int(nsteps*.77),nsteps-delay,32).astype(int)
for k,n in zip(bins,counts):
    assert n>=192
    cities_here=np.concatenate([rng.permutation(np.arange(m)%32) for m in [64,128,n-192]])
    waves=np.concatenate([rng.permutation(np.arange(m)%32) for m in [64,128,n-192]])
    for i in range(n):
        while True:
            name=str(rng.choice(given))+' '+str(rng.choice(given))+' '+str(rng.choice(family))
            if name not in names and tuple(ids(name)[-3:]) not in forbidden and tuple(ids(' '+name)[-3:]) not in forbidden:break
        names.add(name)
        values=[cities[cities_here[i]],f'{rng.choice(months)} {rng.integers(1,29)}, {rng.integers(1940,2001)}',
                str(rng.choice(schools)),str(rng.choice(majors)),str(rng.choice(employers)),str(rng.choice(cities))]
        nameids=[ids(name),ids(' '+name)]
        cached=[]
        for att,value in enumerate(values):
            val=values_cache.setdefault(value,encval(value)) if value not in values_cache else values_cache[value]
            choices=[]
            for j,(a,space,b) in enumerate(forms[att]):
                prefix=a+nameids[int(space)]+b
                sentence=prefix+val
                if len(people)%1000==0:assert sentence==ids(phrases[att][j].format(name)+' '+value+'.')
                choices.append(np.asarray(sentence,dtype=np.uint16))
            cached.append(choices)
        who=len(people);people.append(cached)
        if i<192:
            last=int(ends[waves[i]])
            steps=np.append(rng.choice(np.arange(1,last),k-1,replace=False),last)
            pids=ids(phrases[0][0].format(name));tar=ids(' '+values[0])
            assert len(tar)==1
            probe.append(dict(id=len(probe),person=who,name=name,pool='cal' if i<64 else 'main',k=k,last=last,prompt=pids,target=tar[0]))
        else:steps=rng.choice(np.arange(1,nsteps+1),k,replace=False)
        for st in steps:plan[int(st)].append(who)
print('prepared people',total_people,flush=True)
natural=np.memmap(base/'natural.u16',dtype='<u2',mode='r')
dest=np.memmap(base/'mixed.u16.partial',dtype='<u2',mode='w+',shape=(32768*nsteps+1,))
pos=0;nt=0
for step,schedule in enumerate(plan[1:],1):
    rng.shuffle(schedule);chunks=[[] for _ in range(64)];lengths=[0]*64
    for who in schedule:
        j=int(np.argmin(lengths));doc=people[who]
        for att in rng.permutation(6):
            t=doc[att][rng.integers(5)];chunks[j].append(t);lengths[j]+=len(t)
        chunks[j].append([1]);lengths[j]+=1
    for j,length in enumerate(lengths):
        assert length<511
        start=(step-1)*32768+j*512
        raw=natural[pos:pos+512-length];assert len(raw)==512-length
        if length:
            # Restrict the natural-text cut to the current causal sequence.
            ends_=np.flatnonzero(raw==1)+1
            cut=int(rng.choice(ends_)) if len(ends_) else len(raw)
            dest[start:start+512]=np.concatenate((raw[:cut],*chunks[j],raw[cut:]))
        else:dest[start:start+512]=raw
        pos+=len(raw);nt+=length
    if step%4096==0:print('pack',step,flush=True)
dest[-1]=natural[pos];dest.flush();del dest
(base/'mixed.u16.partial').replace(base/'mixed.u16')
(base/'facts.json').write_text(json.dumps(probe))
def sha(f):
 with f.open('rb') as raw:return hashlib.file_digest(raw,'sha256').hexdigest()
manifest=dict(seed=seed,people=total_people,probes=len(probe),biography_tokens=nt,natural_tokens=pos,
    mix_sha256=sha(base/'mixed.u16'),probe_sha256=sha(base/'facts.json'),val_sha256=sha(base/'validation.u16'),
    tokenizer_sha256=sha(base/'tokenizer.json'),last_steps=ends.tolist())
(p/'mixed-manifest.json').write_text(json.dumps(manifest,indent=2))
print(manifest,flush=True)
