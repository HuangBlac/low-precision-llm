import json,sys,random
from pathlib import Path
from collections import Counter
p=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()/'scripts/eval'))
from run_vllm_overthinking import last_boxed,answers_equal
def rows(p):return [json.loads(l) for l in p.read_text().splitlines()]
def store(path,r):path.write_text(json.dumps(r,indent=2,ensure_ascii=False)+'\n')
def summarize(data,treat,controls,benefit):
 out={}
 for ctrl in controls:
  table={c:{(r['id'],r['seed']):r for r in data if r['condition']==c} for c in (treat,ctrl)}
  t=table[treat];c=table[ctrl];assert t.keys()==c.keys()
  seeds=sorted({s for _,s in t});questions=sorted({q for q,s in t});assert len(t)==len(seeds)*len(questions)
  pairs=Counter((c[k]['label'],t[k]['label']) for k in t)
  delta={k:benefit(t[k])-benefit(c[k]) for k in t}
  byseed={s:sum(delta[q,s] for q in questions) for s in seeds}
  vals=[sum(delta[q,s] for s in seeds)/len(seeds) for q in questions];n=len(questions)
  gen=random.Random(174438191); boots=sorted(100*sum(gen.choices(vals,k=n))/n for _ in range(20000))
  net=sum(delta.values())
  out[ctrl]=dict(n=len(t),net=net,net_by_seed=byseed,delta_pp=100*net/len(t),ci95_pp=[boots[499],boots[19499]],transitions={a+'->'+b:v for (a,b),v in pairs.items()})
 return out
def analyze_a():
 qs={r['id']:r for r in rows(p/'A.jsonl')}
 vals=[]
 for r in rows(p/'A-outputs.jsonl'):
  _,end,final=r['text'].partition('</think>');guess=last_boxed(final);ref=qs[r['id']]['answer']
  success=bool(end and r['finish_reason']=='stop' and answers_equal(ref,guess))
  vals.append(dict(id=r['id'],seed=r['seed'],condition=r['condition'],label='C' if success else 'F',boxed=guess,gold=ref,closed=bool(end),finish_reason=r['finish_reason']))
 assert len(vals)==72==len({(v['id'],v['seed'],v['condition']) for v in vals})
 (p/'A-grades.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in vals))
 return summarize(vals,'correct',['original','paraphrase'],lambda r:int(r['label']=='C'))
if __name__=='__main__':
 if sys.argv[1]=='A':store(p/'A-metrics.json',analyze_a())
 else:
  data=rows(p/'B-grades.jsonl')
  store(p/'B-metrics.json',summarize(data,sys.argv[2],sys.argv[3:],lambda r:-int(r['label']=='E')))
