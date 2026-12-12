import hashlib,json,re,random
from decimal import Decimal
from pathlib import Path

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'2026-12-04-finqa-condition-mps-9f325_3e'/'cases.jsonl'
SOURCE_SHA='b5110fdd9d55cb0935bf4a8af9e9492c852f555506c4e5c9c65b01fdb47c01a2'
TYPES=('two_explicit','one_cutoff','two_cutoff')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def make(kind):
    assert sha(SOURCE)==SOURCE_SHA
    rs=[json.loads(l) for l in SOURCE.read_text().splitlines()]
    rng=random.Random(174438191)
    positions={}
    for split in ('train','dev','test'):
        pages=[r['page'] for r in rs if r['split']==split];rng.shuffle(pages)
        for i,page in enumerate(pages):positions[page]=(i%2,(i//2)%2)
    for r in rs:
        lines=r['prompts']['usual'].splitlines()
        names=[l.split(' | ')[0] for l in lines[1:3]]
        row=r['target_row']
        y=sorted(map(int,lines[0].split(' | ')[1:]))
        val={tuple(a):v for a,v in zip(r['option_semantics'],r['options'])}
        pos,distractor_pos=positions[r['page']]
        order={row:([2,1] if pos==0 else [1,2]),1-row:([2,1] if distractor_pos==0 else [1,2])}
        body=[]
        for i in ([row] if kind=='one_cutoff' else [0,1]):
            l,h=order[i]
            body.append(f"{names[i]} | Start {y[0]}: {val[i,l][1]} | Left: {y[l]} = {val[i,l][0]} | Right: {y[h]} = {val[i,h][0]}")
        for g,end in [('usual',2),('variant',1)]:
            rule=(f"for {y[end]}" if kind=='two_explicit' else
                  f"for the latest year {'up to and including' if end==2 else 'strictly before'} {y[2]}")
            r['prompts'][g]='\n'.join(body+[f"Change in {names[row]} from start: take the ending value {rule}. Which column supplies it?",'Column:'])
        r['options']=[val[row,k] for k in order[row]]
        r['gold']={'usual':order[row].index(2),'variant':order[row].index(1)}
        for g,i in r['gold'].items():
            a,b=r['options'][i];assert Decimal(a)-Decimal(b)==Decimal(r['gold_answers'][g])
    return rs
