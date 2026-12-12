"""Fresh word-level biographies, frequency-weighted ID validation and fixed probes."""
import json,hashlib,re
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent
dst=p/'corpus';dst.mkdir(exist_ok=True)
seed=174438191
rng=np.random.default_rng(seed);valrng=np.random.default_rng(seed+1)
bins=2**np.arange(9)
templates=[
 ['{name} was born on','The birthday of {name} is','{name} celebrates a birthday on','The date of birth of {name} is','Birth records date the birth of {name} to'],
 ['{name} was born in','The birthplace of {name} is','{name} came into the world in','Birth records place {name} in','The birth city of {name} is'],
 ['{name} studied at','The alma mater of {name} is','{name} graduated from','The university attended by {name} was','{name} earned a degree from'],
 ['{name} majored in','{name} completed a degree in','The academic major of {name} was','{name} studied the subject of','The subject chosen by {name} was'],
 ['{name} worked at','The employer of {name} was','{name} was employed by','{name} joined the firm','The company that hired {name} was'],
 ['{name} worked in','The work city of {name} was','{name} relocated to work in','The office of {name} was located in','{name} found a job in']]
vocab={'<pad>':0,'<eos>':1}
def words(ws):
    return [vocab.setdefault(w,len(vocab)) for w in ws]
def names(prefix,n):return words([f'{prefix}{i:03d}' for i in range(n)])
namesets=[names(prefix,512) for prefix in ['Lan','Mir','Lor']]
cities=names('C',480); unis=names('U',270); majors=names('S',120); firms=names('K',270)
months=words('January February March April May June July August September October November December'.split())
days=words(map(str,range(1,32)));years=words(map(str,range(1920,2001)))
dot,comma,uni,inc=words(['.',',','University','Inc'])
pref=[]
for forms in templates:
    row=[]
    for f in forms:
        left,right=f.split('{name}');row.append((words(left.split()),words(right.split())))
    pref.append(row)
assert len(vocab)<=2944
value_lens=[4,1,2,1,2,1]
mean_len=1+sum(3+1+v+np.mean([len(a)+len(b) for a,b in forms]) for forms,v in zip(pref,value_lens))
perbin=round(31600000/(511*mean_len)); N=perbin*9
people=[];names_seen=set()
for i in range(N):
    while True:
        name=tuple(int(rng.choice(s)) for s in namesets)
        if name not in names_seen:break
    names_seen.add(name)
    vals=[[int(rng.choice(months)),int(rng.choice(days)),comma,int(rng.choice(years))],[int(rng.choice(cities))],[int(rng.choice(unis)),uni],[int(rng.choice(majors))],[int(rng.choice(firms)),inc],[int(rng.choice(cities))]]
    people.append((list(name),vals))
choices=rng.random((N,)); group=np.zeros(N,np.int8)
for b in range(9):
    indices=np.arange(b,N,9);members=indices[np.argsort(choices[indices])]
    group[members[:200]]=1
# Every person's exposures use the same unconditional full-stream shuffle.
all_ids=np.repeat(np.arange(N),bins[np.arange(N)%9]);rng.shuffle(all_ids)
assert np.array_equal(np.bincount(all_ids),bins[np.arange(N)%9])
def bio(who,ordr,forms):
    name,vals=people[who];doc=[]
    for a in ordr:
        l,r=pref[a][forms[a]]
        doc.extend(l);doc.extend(name);doc.extend(r);doc.extend(vals[a]);doc.append(dot)
    doc.append(1)
    return doc
def build(ids,gen,file,training):
    last=np.zeros(N,np.int64);counts=np.zeros((6,5),np.int64);pos=0
    with file.open('wb') as fh:
        for start in range(0,len(ids),1024):
            chunk=ids[start:start+1024];order=gen.random((len(chunk),6)).argsort(1);forms=gen.integers(5,size=(len(chunk),6))
            buf=[]
            for j,i in enumerate(chunk):
                doc=bio(i,order[j],forms[j]);buf.extend(doc)
                last[i]=pos+len(buf)-1
            for a in range(6):counts[a]+=np.bincount(forms[:,a],minlength=5)
            np.asarray(buf,dtype='<u2').tofile(fh);pos+=len(buf)
    return pos,last,counts
train_len,last,train_tpl=build(all_ids,rng,dst/'train.u16',True)
valid_ids=valrng.choice(N,size=2000,replace=True,p=bins[np.arange(N)%9]/len(all_ids))
val_len,_,val_tpl=build(valid_ids,valrng,dst/'val.u16',False)
# Select calibration people solely by schedule, before either model runs. A
# full lag must fit inside training. At very high exposures fewer may qualify.
steps=(train_len-2)//32768+1
for b in range(9):
    eligible=np.flatnonzero((np.arange(N)%9==b)&(group==0)&(((last-1)//32768+1+16)<=steps))
    ordered=eligible[np.argsort(choices[eligible])]
    group[ordered[:64]]=2
probes=[]
for i,(name,values) in enumerate(people):
    if group[i]==0:continue
    for a in range(6):
        l,r=pref[a][0]
        probes.append(dict(person=i,attribute=a,k=int(bins[i%9]),pool='main' if group[i]==1 else 'cal',prompt=l+name+r,target=values[a][0],last=int(last[i]-1)//32768+1))
(dst/'probes.json').write_text(json.dumps(probes))
(dst/'lexicon.json').write_text(json.dumps(vocab))
steps=(train_len-2)//32768+1
assert all(z['last']+16<=steps for z in probes if z['pool']=='cal')
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
manifest=dict(seed=seed,n_people=N,per_bin=perbin,model_vocab=2944,actual_vocab=len(vocab),template_text=templates,train_tokens=train_len-1,steps=steps,val_tokens=val_len-1,val_bios=2000,
    validation_bin_counts=np.bincount(valid_ids%9,minlength=9).tolist(),train_template_hist=train_tpl.tolist(),val_template_hist=val_tpl.tolist(),
    probe_count=len(probes),main_people_per_bin=200,cal_people_per_bin=[int(np.sum((group==2)&(np.arange(N)%9==b))) for b in range(9)],delay_steps=16,cal_last_range=[min(z['last'] for z in probes if z['pool']=='cal'),max(z['last'] for z in probes if z['pool']=='cal')],hashes={n:sha(dst/n) for n in ['train.u16','val.u16','probes.json','lexicon.json']})
(p/'data.json').write_text(json.dumps(manifest,indent=2))
print(N,steps,train_len,val_len,len(vocab),flush=True)
