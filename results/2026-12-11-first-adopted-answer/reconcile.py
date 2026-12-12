"""Resolve endpoint-definition differences between the exact quote pass and sentence-index audit."""
from boundary_review import *
def do(id):
    d=out/'boundary-decisions';d.mkdir(exist_ok=True);p=d/(id+'.json')
    if p.exists():return
    a=read(out/'locked'/(id+'.json'));b=read(out/'boundary'/(id+'.json'))
    if (a['status'],a['t_ans'])==(b['status'],b['t_ans']) and '?' not in a['quote'][-3:]:
        return
    us=units(id);payload=dict(question=data[id]['question'],reference=data[id]['reference'],units=[[j,t] for j,(_,_,t) in enumerate(us)],candidates={k:{'status':v['status'],'evidence':v['quote'],'end_char':v.get('char_end'),'reason':v['reason']} for k,v in [('a',a),('b',b)]})
    msg='''Blind final adjudication: inspect original math including the reference and chronological units, not final labels. Output JSON {"pick":"a|b|new|N|U","unit":int,"reason":"brief mathematical reason and why earlier apparent answers qualify or not"}. Pick the EARLIEST complete conclusion clause that targets the actual question, equivalently correct, already supported, affirmatively adopted. Earlier genuine adoption survives later retraction. Avoid a speculative question; when an affirmative calculation before the question already explicitly solves the final target, use the earlier conclusion. An unsimplified expression adopted AS the final target qualifies. A memorized or approximate correct guess without sufficient supporting math does not. Candidate a,b are noisy, may both be wrong. An equivalently stated correct clause earlier takes precedence over a long later verification; prefer the quote ending the correct independent clause when both identify the same sentence. Pick new and provide a zero-based unit index if this corrects both endpoints. Pick N for no supported adoption, U for unresolved. Never use number-string matching alone.'''
    for n in range(5):
        try:
            v=call(msg,payload);pk=v['pick'];why=v['reason'];assert why and pk in ('a','b','new','N','U')
            if pk in ('a','b'):r=dict(a if pk=='a' else b);r['reason']=why
            elif pk=='new':assert 0<=v['unit']<len(us);r=norm(id,v['unit'],why)
            else:r=dict(status=pk,seg=-1,t_ans=None,quote='',reason=why)
            write(p,dict(thinking=r));return
        except Exception:
            if n==4:raise
            time.sleep(2**n)
if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=10) as pool:
        jobs={};remaining=set(keys)
        for _ in range(180):
            for id in list(remaining):
                if (out/'boundary'/(id+'.json')).exists() and (out/'locked'/(id+'.json')).exists():
                    jobs[pool.submit(do,id)]=id;remaining.remove(id)
            if not remaining:break
            time.sleep(2)
        if remaining:print('boundary missing',remaining,flush=True)
        for f in as_completed(jobs):
            try:f.result()
            except Exception as e:print('failed',jobs[f],str(e)[:60],flush=True)
