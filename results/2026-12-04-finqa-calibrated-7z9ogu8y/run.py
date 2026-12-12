import sys,gc,json,hashlib,shutil,time
from decimal import Decimal
from pathlib import Path
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer,AutoModelForCausalLM
from core import prepare_batch,last_hidden,wrap,make_schedule,SEEDS,SEED
import core
from task import ROOT,save,sha,make,TYPES

MODEL=next((Path.home()/'.cache/qwen-w8-eval').glob('*/config.json')).parent
TEMP=ROOT/'weights';TEMP.mkdir(exist_ok=True)
MAX=96
core.STEPS=MAX+16
tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
letter=[tok.encode(' '+x,add_special_tokens=False) for x in ('Left','Right')]
assert all(len(x)==1 for x in letter)
letters=torch.tensor([x[0] for x in letter],device='mps')
def load():return AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True)
def data(kind):
    rows=make(kind)
    digest=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    for r in rows:
        r['token_ids']={g:tok.encode(s,add_special_tokens=False) for g,s in r['prompts'].items()}
        for g,s in r['prompts'].items():
            assert tok.encode(s+' '+('Left','Right')[r['gold'][g]],add_special_tokens=False)==r['token_ids'][g]+letter[r['gold'][g]]
    return rows,digest
def append(p,x):
    with p.open('a') as f:f.write(json.dumps(x)+'\n')
@torch.no_grad()
def evaluate(model,rows,split):
    batch=sorted([(r,g) for r in rows if r['split']==split for g in ('usual','variant')],key=lambda a:len(a[0]['token_ids'][a[1]]))
    rec=[]
    for i in range(0,len(batch),16):
        micro=batch[i:i+16];ids,pos=prepare_batch(micro,'mps')
        logits=model.lm_head(last_hidden(model,ids,pos)).float()
        targets=torch.tensor([r['gold'][g] for r,g in micro],device='mps')
        losses=F.cross_entropy(logits,letters[targets],reduction='none').tolist()
        preds=logits[:,letters].argmax(-1).tolist()
        for (r,g),loss,pred in zip(micro,losses,preds):
            a,b=r['options'][pred]; ans=Decimal(a)-Decimal(b);ok=ans==Decimal(r['gold_answers'][g])
            assert ok==(pred==r['gold'][g])
            rec.append(dict(page=r['page'],report=r['report'],cond=g,gold=r['gold'][g],pred=pred,answer=str(ans),ok=ok,nll=loss))
    return rec
def overview(rs):
    by={g:{z['page']:z for z in rs if z['cond']==g} for g in ('usual','variant')}
    u,v=by.values();n=len(u);assert u.keys()==v.keys()
    return dict(n=n,usual=sum(z['ok'] for z in u.values())/n,variant=sum(z['ok'] for z in v.values())/n,
                usual_only=sum(u[k]['ok'] and not v[k]['ok'] for k in u),both=sum(u[k]['ok'] and v[k]['ok'] for k in u),
                nll=sum(z['nll'] for z in rs)/len(rs))
def qualifies(s):return s['usual']>=.75 and .55<=s['variant']<=.9 and s['usual_only']>=5 and s['both']>=12
def fit(mode,kind,lock=None):
    rows,digest=data(kind);schedule=make_schedule([r for r in rows if r['split']=='train'])
    stream=hashlib.sha256(json.dumps([[(r['page'],g) for r,g in b] for b in schedule]).encode()).hexdigest()
    if lock:assert digest==lock['cases_sha'] and stream==lock['stream_sha'] and sha(ROOT/'protocol.md')==lock['protocol_sha']
    path=ROOT/(kind+'-'+mode+'-dev.jsonl');assert not path.exists()
    torch.manual_seed(SEED);SEEDS.seed(SEED)
    model=load().float().to('mps').train()
    had=torch.ones(1,1)
    for _ in range(4):had=torch.cat((torch.cat((had,had),1),torch.cat((had,-had),1)),0)
    assert wrap(model,mode,(had/4).to('mps'))==168
    opt=torch.optim.AdamW(model.parameters(),lr=2e-5,betas=(.9,.95),weight_decay=.01,foreach=False)
    shadow=load().to('mps').eval()
    prior=False;best=None
    stop=MAX if lock is None else lock['step']+16
    for step in range(stop+1):
        if step:
            batch=schedule[step-1];opt.zero_grad(set_to_none=True);opt.param_groups[0]['lr']=2e-5*min(1,step/8)
            for j in range(0,8,2):
                micro=batch[j:j+2];ids,pos=prepare_batch(micro,'mps');h=last_hidden(model,ids,pos)
                logits=F.linear(h.bfloat16(),model.lm_head.weight.bfloat16()).float()
                ids_y=torch.tensor([r['gold'][g] for r,g in micro],device='mps')
                loss=F.cross_entropy(logits,letters[ids_y])/4;loss.backward()
                del h,logits,loss
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=False)
            assert torch.isfinite(norm).item()
            opt.step();opt.zero_grad(set_to_none=True);torch.mps.synchronize();torch.mps.empty_cache()
        evaluate_now=step%4==0 if not lock else step==0 or step>=max(1,lock['step']-16)
        if not evaluate_now:continue
        shadow.load_state_dict(model.state_dict())
        vals=evaluate(shadow,rows,'dev');stats=overview(vals)
        append(path,dict(step=step,**stats));print(mode,kind,step,stats,flush=True)
        if lock is None:
            ok=qualifies(stats)
            if step>=16 and prior and ok:
                shadow.save_pretrained(TEMP/'bf16')
                locked=dict(kind=kind,step=step,dev=stats,cases_sha=digest,stream_sha=stream,seed=SEED,protocol_sha=sha(ROOT/'protocol.md'),
                            model_sha=sha(MODEL/'model.safetensors'),weight_sha=sha(TEMP/'bf16/model.safetensors'),timestamp=time.time())
                save(ROOT/'lock.json',locked);return
            prior=ok and step>0
        elif step:
            score=(abs(stats['nll']-lock['dev']['nll']),abs(step-lock['step']),step)
            if best is None or score<best:
                best=score;shadow.save_pretrained(TEMP/'fp-match')
                save(ROOT/'fp-match.json',dict(step=step,dev=stats,weight_sha=sha(TEMP/'fp-match/model.safetensors')))
            if step==lock['step']:shadow.save_pretrained(TEMP/'fp-equal')
    gc.collect()
if __name__=='__main__':
    if sys.argv[1]=='screen':
        assert not (ROOT/'lock.json').exists()
        fit('bf16',sys.argv[2])
    elif sys.argv[1]=='fp':
        lock=json.loads((ROOT/'lock.json').read_text()); assert lock['weight_sha']==sha(TEMP/'bf16/model.safetensors')
        assert lock['model_sha']==sha(MODEL/'model.safetensors')
        fit('nvfp4',lock['kind'],lock)
    elif sys.argv[1]=='test':
        lock=json.loads((ROOT/'lock.json').read_text());rows,digest=data(lock['kind']);assert digest==lock['cases_sha']
        m=json.loads((ROOT/'fp-match.json').read_text())
        for name,expected in [('bf16',lock['weight_sha']),('fp-match',m['weight_sha']),('fp-equal',None)]:
            p=TEMP/name
            if expected:assert sha(p/'model.safetensors')==expected
            model=AutoModelForCausalLM.from_pretrained(p,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).to('mps').eval()
            validation=overview(evaluate(model,rows,'dev'));save(ROOT/(name+'-validation-replay.json'),validation)
            reference=lock['dev'] if name=='bf16' else m['dev'] if name=='fp-match' else next(x for x in map(json.loads,(ROOT/(lock['kind']+'-nvfp4-dev.jsonl')).read_text().splitlines()) if x['step']==lock['step'])
            assert abs(validation['nll']-reference['nll'])<1e-6 and validation['usual']==reference['usual'] and validation['variant']==reference['variant']
            save(ROOT/(name+'-test.json'),evaluate(model,rows,'test'));del model;torch.mps.empty_cache()
