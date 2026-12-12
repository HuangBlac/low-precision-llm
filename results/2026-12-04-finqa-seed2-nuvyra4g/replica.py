import gc,hashlib,json,sys
from pathlib import Path
from panel import tasks,attrs,P,ROOT,save,sha,meta
from run import core,data,load,wrap,make_schedule,prepare_batch,last_hidden,letters,evaluate,overview,MODEL,SEEDS,tok
import torch
from torch.nn import functional as F

SEED=135725581
core.SEED=SEED
core.STEPS=72
FIX=(0,16,32,56,72)
ANCHORS=(16,32,56)
def read(p):return json.loads(p.read_text())
def load_rows(p):return [json.loads(l) for l in p.read_text().splitlines()]
def dump_line(p,row):
    with p.open('a') as out:out.write(json.dumps(row)+'\n')

@torch.no_grad()
def panel_read(shadow,mode,step):
    buf=sorted([(r,g) for r in tasks for g in ('usual','variant')],key=lambda rg:len(rg[0]['token_ids'][rg[1]]))
    result=[]
    for i in range(0,len(buf),16):
        batch=buf[i:i+16];ids,pos=prepare_batch(batch,'mps')
        logits=shadow.lm_head(last_hidden(shadow,ids,pos)).float()
        gold=torch.tensor([r['gold'][g] for r,g in batch],device='mps')
        loss=F.cross_entropy(logits,letters[gold],reduction='none').tolist()
        z=logits[:,letters];margin=(z[:,0]-z[:,1]).tolist(); choice=z.argmax(1).tolist()
        for (r,g),n,m,p in zip(batch,loss,margin,choice):
            t=r['gold'][g];result.append(dict(page=r['page'],report=r['report'],cond=g,ok=t==p,gold=t,pred=p,
                                               nll=n,margin=m if t==0 else -m))
    return result

def fit(mode):
    statsfile=ROOT/(mode+'-trace.jsonl');assert not statsfile.exists()
    rows,dh=data('two_explicit');schedule=make_schedule([r for r in rows if r['split']=='train'])
    sh=hashlib.sha256(json.dumps([[(r['page'],g) for r,g in b] for b in schedule]).encode()).hexdigest()
    assert dh==read(P/'lock.json')['cases_sha']
    ident=dict(model_sha=sha(MODEL/'model.safetensors'),case_sha=dh,stream_sha=sh,seed=SEED,protocol_sha=sha(ROOT/'protocol.md'))
    if mode=='bf16': save(ROOT/'identity.json',ident)
    else: assert ident==read(ROOT/'identity.json')
    torch.manual_seed(SEED);SEEDS.seed(SEED)
    model=load().float().to('mps').train();shadow=load().to('mps').eval()
    H=torch.ones(1,1)
    for _ in range(4):H=torch.cat((torch.cat((H,H),1),torch.cat((H,-H),1)),0)
    assert wrap(model,mode,(H/4).to('mps'))==168
    opt=torch.optim.AdamW(model.parameters(),lr=2e-5,betas=(.9,.95),weight_decay=.01,foreach=False)
    best={}; best_step={}
    bfdev={s['step']:s['nll'] for s in load_rows(ROOT/'bf16-trace.jsonl')} if mode=='nvfp4' else {}
    for step in range(73):
        if step:
            batch=schedule[step-1];opt.zero_grad(set_to_none=True);opt.param_groups[0]['lr']=2e-5*min(1,step/8)
            for j in range(0,8,2):
                micro=batch[j:j+2];ids,pos=prepare_batch(micro,'mps');h=last_hidden(model,ids,pos)
                logits=F.linear(h.bfloat16(),model.lm_head.weight.bfloat16()).float()
                y=torch.tensor([r['gold'][g] for r,g in micro],device='mps')
                loss=F.cross_entropy(logits,letters[y])/4;loss.backward();del logits,loss,h
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=False)
            assert torch.isfinite(norm).item()
            opt.step();opt.zero_grad(set_to_none=True);torch.mps.synchronize();torch.mps.empty_cache()
        if not (step in FIX or mode=='nvfp4' and step%2==0):continue
        shadow.load_state_dict(model.state_dict())
        dv=overview(evaluate(shadow,rows,'dev'));stat=dict(step=step,**dv)
        if step in FIX: stat['train_balanced']=overview(evaluate(shadow,rows,'train'))
        dump_line(statsfile,stat)
        if step in FIX: print(mode,step,stat,flush=True)
        candidates=[]
        if mode=='nvfp4' and step:
            for target in ANCHORS:
                if abs(step-target)>16: continue
                key=(abs(dv['nll']-bfdev[target]),abs(step-target),step)
                if target not in best or key<best[target]:
                    best[target]=key;best_step[target]=step;candidates.append(target)
        # The only write/keep decision for a candidate uses dev loss; no panel statistic enters selection.
        if step in FIX or candidates:
            save(ROOT/f'{mode}-{step:02d}-panel.json',panel_read(shadow,mode,step))
    if mode=='nvfp4':save(ROOT/'matches.json',best_step)
if __name__=='__main__':fit(sys.argv[1])
