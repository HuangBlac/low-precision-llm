from pathlib import Path
import csv,json,sys,random,hashlib,bisect,time,os
from concurrent.futures import ThreadPoolExecutor,as_completed
out=Path(__file__).resolve().parent
prev=out.parent/'2026-12-11-first-adopted-answer'
sys.path.insert(0,str(prev))
from run_labels import call
def read(p):return json.loads(p.read_text())
def lines(p):return list(map(json.loads,p.open()))
def csvs(p):return list(csv.DictReader(p.open()))
key={(v['problem_id'],v['seed'],v['model']):v['blind_id'] for v in lines(out.parent/'2026-12-10-dev-natural-first-error/pairing-key.jsonl')}
prevs={v['blind_id']:v for v in lines(prev/'labels.jsonl')}
source=Path(Path('/tmp/lp-first-error-1210-work').read_text().strip())
assert hashlib.sha256((source/'blind.jsonl').read_bytes()).hexdigest()==(out.parent/'2026-12-10-dev-natural-first-error/blinded-input.sha256').read_text().strip()
texts={v['id']:v for v in lines(source/'blind.jsonl')}; offsets=read(source/'offsets.json')
cases={}; rng=random.Random(174438191)
for group,rs in [('A',[r for r in csvs(prev/'ledger-A.csv') if r['A_bucket'].startswith('never_')]),('B',[r for r in csvs(prev/'ledger-B.csv') if r['delta_pre'] and int(r['delta_pre'])>int(r['delta_post'])])]:
 for i,row in enumerate(rs,1):
    pid=row['problem_id']; seed=int(row['seed']); ids=[key[pid,seed,m] for m in ['bf16','w3a16_gptq_cot']]
    assert ids[1]==row.get('w3_id',row.get('blind_id'))
    labels=['X','Y'];rng.shuffle(labels)
    case=f'{group}{i:02}';cases[case]=dict(pid=pid,seed=seed,b=labels[0],w=labels[1],group=group,ids=ids,delta_pre=row.get('delta_pre',''),parts={})
    for side,id in zip(labels,ids):
        parts=texts[id]['parts']
        if group=='B':
            end=offsets[id][prevs[id]['t_ans']-1];parts=[[at,s[:end-at]] for at,s in parts if at<end]
            assert sum(len(s) for at,s in parts)==end
        cases[case]['parts'][side]=parts
assert [sum(r['group']==g for r in cases.values()) for g in ['A','B']]==[21,30]
prompt=(out/'read-prompt.txt').read_text()
def process(case):
    path=out/'paired-reads'/(case+'.json')
    if path.exists():return
    r=cases[case];basis=texts[r['ids'][0]]
    payload=dict(question=basis['question'],reference=basis['reference'],**{k:[[i,s] for i,(_,s) in enumerate(r['parts'][k])] for k in ('X','Y')})
    for attempt in range(5):
        try:
            res=call(prompt+(' Quotes must be literal; use short unique substrings.' if attempt else ''),payload)
            assert res['obstacle'].strip()
            for side,id in zip([r['b'],r['w']],r['ids']):
                part=r['parts'][side]; evidence=[]
                for seg,q in res[side]['anchors']:
                    if not isinstance(q,str) or not q.strip():continue
                    if not (isinstance(seg,int) and 0<=seg<len(part) and part[seg][1].count(q)==1):
                        match=[i for i,(_,s) in enumerate(part) if q in s]
                        if len(match)!=1 or part[match[0]][1].count(q)!=1:continue
                        seg=match[0]
                    at,s=part[seg];start=at+s.index(q);end=start+len(q)
                    evidence.append(dict(quote=q,start=bisect.bisect_right(offsets[id],start)+1,end=bisect.bisect_left(offsets[id],end)+1,segment=seg))
                assert evidence and res[side]['account'].strip()
                res[side]['evidence']=evidence;del res[side]['anchors']
            entry={k:v for k,v in r.items() if k not in ['parts','b','w']};entry.update(case=case,obstacle=res['obstacle'],bf16=res[r['b']],w3=res[r['w']])
            path.write_text(json.dumps(entry,ensure_ascii=False,indent=2));return
        except Exception as exc:
            if attempt==4:raise
            time.sleep(min(2**attempt,8))
if __name__=='__main__':
    (out/'paired-reads').mkdir(exist_ok=True)
    ids=list(cases);rng.shuffle(ids)
    with ThreadPoolExecutor(max_workers=10) as ex:
        jobs={ex.submit(process,k):k for k in ids}
        for f in as_completed(jobs):
            try:f.result()
            except Exception as e:print('failed',jobs[f],type(e).__name__,flush=True)
    print('saved',len(list((out/'paired-reads').glob('*.json'))),flush=True)
