from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import sys,json,subprocess,os,time,urllib.request,urllib.error,random,bisect
out=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def write(p,o):
    temp=p.with_suffix('.tmp');temp.write_text(json.dumps(o,ensure_ascii=False));temp.replace(p)
data=read(out/'blinded-text-and-final.json');ends=read(out/'token-end-chars.json');keys=read(out/'key.json')
token=subprocess.check_output(['/usr/bin/security','find-generic-password','-s','ai.stepfun.step-plan','-a','default','-w'],text=True).strip()
def call(inst,payload):
    body=dict(model='step-5',temperature=0,reasoning_effort='low',max_tokens=2500,response_format={'type':'json_object'},messages=[{'role':'system','content':inst},{'role':'user','content':json.dumps(payload,ensure_ascii=False)}])
    req=urllib.request.Request('https://api.stepfun.ai/step_plan/v1/chat/completions',data=json.dumps(body).encode(),headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=180) as res:reply=json.load(res)
    return json.loads(reply['choices'][0]['message']['content'].strip().removeprefix('```json').removesuffix('```').strip())
base=(out/'judge-prompt.txt').read_text()
fate=(out/'fate-prompt.txt').read_text()
def packet(id):
    r=data[id];return dict(id=id,question=r['question'],reference=r['reference'],thinking=[[j,s] for j,(p,s) in enumerate(r['parts'])])
def located(id,obj):
    assert obj['status'] in ('Y','N','U') and obj['reason'].strip()
    if obj['status']!='Y':return {**obj,'seg':-1,'quote':'','t_ans':None}
    q=obj['quote'];s=obj['seg'];parts=data[id]['parts']
    assert isinstance(q,str) and len(q.strip())>0
    if not (isinstance(s,int) and 0<=s<len(parts) and parts[s][1].count(q)==1):
        found=[j for j,(_,t) in enumerate(parts) if q in t];assert len(found)==1 and parts[found[0]][1].count(q)==1;s=found[0]
    offset,text=parts[s];end=offset+text.index(q)+len(q)
    return {**obj,'seg':s,'char_end':end,'t_ans':bisect.bisect_left(ends[id],end)+1}
def labelled(id,phase):
    d=out/phase;d.mkdir(exist_ok=True);p=d/(id+'.json')
    if p.exists():return read(p)
    msg=base;pay=packet(id)
    if phase=='read2':msg+=' Independently search for an earlier supported adoption, especially intermediate-equivalent expressions used as final results. Reject early guesses and matches to an intermediate value.'
    if phase=='arbitrate':
        msg+=' Resolve disagreement from scratch. Inspect events earlier than BOTH proposed quotes and pick earliest justified conclusion; choose precise end, not a later repetition.'
        pay['prior_reads']=[read(out/k/(id+'.json')) for k in ('read1','read2')]
    if phase=='fate':
        msg=fate;pay.update(thinking_read=read(out/'locked'/(id+'.json')),final=data[id]['final'],end_reason=keys[id]['finish'],thinking_closed=keys[id]['closed'])
    for attempt in range(4):
        try:
            v=call(msg,pay)
            if phase=='fate':
                assert v['anywhere'] in ('Y','N','U') and v['first_stage'] in ('thinking','final','none','uncertain') and v['fate'] in ('wrong_replacement','verification_cut','other_think_cut','final_truncation','format_extraction','other_or_ambiguous','never','complete')
                q=v['quote']
                if q:assert v['stage'] in ('thinking','final') and q in (data[id]['final'] if v['stage']=='final' else ''.join(x[1] for x in data[id]['parts']))
                if v['anywhere']=='Y':assert q and v['first_stage'] in ('thinking','final')
            else:v=located(id,v)
            write(p,v);return v
        except (AssertionError,ValueError,KeyError,TypeError,IndexError) as exc:
            msg+=' Prior response did not validate. Give exact literal text, preserving spacing and LaTeX. Select a unique short ending from ONE numbered segment. Check enum and keys.'
        except urllib.error.HTTPError as exc:
            if exc.code in (401,402,403):raise
            print('http',exc.code,id,phase,flush=True);time.sleep(3*2**attempt)
        except (OSError,TimeoutError) as exc:
            print(type(exc).__name__,id,phase,flush=True);time.sleep(3)
    raise RuntimeError(id+' '+phase)
def run(id):
    a=labelled(id,'read1');b=labelled(id,'read2')
    same=(a['status'],a['t_ans'])==(b['status'],b['t_ans'])
    v=a if same and a['status']!='U' else labelled(id,'arbitrate')
    d=out/'locked';d.mkdir(exist_ok=True);write(d/(id+'.json'),v)
    if keys[id]['ledger']=='A' or v['status']!='Y':labelled(id,'fate')
if __name__=='__main__':
    ids=list(keys);random.Random(174438191).shuffle(ids)
    with ThreadPoolExecutor(max_workers=12) as pool:
        tasks={pool.submit(run,k):k for k in ids}
        for j,f in enumerate(as_completed(tasks)):
            try:f.result()
            except Exception as e:print('FAILED',tasks[f],str(e)[:80],flush=True)
            if j%12==0:print('completed tasks',j+1,flush=True)
