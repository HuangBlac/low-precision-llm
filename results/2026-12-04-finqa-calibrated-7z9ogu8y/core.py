"""Paired full-parameter MPS screen. Only transformer projection operand precision differs."""
import argparse
import csv
import gc
import hashlib
import json
import math
import random
import time
from decimal import Decimal
from pathlib import Path
from types import MethodType

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from precision import Projection, SEEDS

SEED = 174438191
BATCH = 8
STEPS = 64
CHECKS = (0,16,32,48,64)
ROOT = Path(__file__).resolve().parent

def append_json(path, data):
    with path.open('a') as f:
        f.write(json.dumps(data,ensure_ascii=False)+'\n')

def make_schedule(examples):
    rng = random.Random(SEED)
    decks = {}
    schedule = []
    for _ in range(STEPS):
        slots = [('usual',0)]*3 + [('usual',1)]*3 + [('variant',0),('variant',1)]
        rng.shuffle(slots)
        batch = []
        for group,label in slots:
            key=(group,label)
            if not decks.get(key):
                decks[key]=[i for i,x in enumerate(examples) if x['gold'][group]==label]
                rng.shuffle(decks[key])
            batch.append((examples[decks[key].pop()],group))
        schedule.append(batch)
    return schedule

def prepare_batch(batch,device):
    lens = [len(row['token_ids'][g]) for row,g in batch]
    width = (max(lens)+15)//16*16
    ids = [row['token_ids'][g]+[0]*(width-n) for (row,g),n in zip(batch,lens)]
    return torch.tensor(ids,device=device),torch.tensor(lens,device=device)-1

def last_hidden(model,ids,pos):
    # Causal attention prevents the unused right padding from affecting earlier tokens.
    h = model.model(input_ids=ids,use_cache=False).last_hidden_state
    return h[torch.arange(len(pos),device=ids.device),pos]

def wrap(model,mode,had):
    count = 0
    def projected(layer,x):
        out = Projection.apply(x.float(),layer.weight,mode,had)
        return out if layer.bias is None else out+layer.bias
    for layer in model.model.layers:
        for block in (layer.self_attn,layer.mlp):
            for module in block.children():
                if isinstance(module,torch.nn.Linear):
                    module.forward=MethodType(projected,module)
                    count += 1
    assert count == 7*len(model.model.layers)
    return count

@torch.no_grad()
def evaluate(shadow,training,step,mode,splits,letters,out):
    shadow.load_state_dict(training.state_dict())
    records=[]
    for split in ('dev','test'):
        buf = [(r,g) for r in splits[split] for g in ('usual','variant')]
        # Use length bucketing only for evaluation; every row remains uniquely identifiable.
        buf.sort(key=lambda rg:len(rg[0]['token_ids'][rg[1]]))
        for i in range(0,len(buf),16):
            batch = buf[i:i+16]
            ids,pos=prepare_batch(batch,'mps')
            logits=shadow.lm_head(last_hidden(shadow,ids,pos)).float()
            restricted=logits.index_select(1,letters)
            gold_idx=torch.tensor([r['gold'][g] for r,g in batch],device='mps')
            losses=F.cross_entropy(logits,letters[gold_idx],reduction='none').cpu().tolist()
            preds=restricted.argmax(1).cpu().tolist()
            unconstrained=logits.argmax(1).cpu().tolist()
            for (r,g),l,p,u in zip(batch,losses,preds,unconstrained):
                aa,bb=r['options'][p]
                numeric=str(Decimal(aa)-Decimal(bb))
                ok=Decimal(numeric)==Decimal(r['gold_answers'][g])
                assert ok == (p==r['gold'][g])
                row,end=r['option_semantics'][p]
                err=('ok' if ok else 'row_and_year' if row!=r['target_row'] and end!=(2 if g=='usual' else 1)
                     else 'row' if row!=r['target_row'] else 'year')
                records.append(dict(split=split,page=r['page'],report=r['report'],cond=g,step=step,
                                    gold=r['gold'][g],pred=p,answer=numeric,correct=ok,error=err,
                                    nll=l,open_top_id=u))
    path=out/f'{mode}-predictions.jsonl'
    with path.open('a') as f:
        for rec in records:
            f.write(json.dumps(rec,ensure_ascii=False)+'\n')
    dev=[x for x in records if x['split']=='dev']
    print(mode,step,'dev nll',round(sum(z['nll'] for z in dev)/len(dev),4),
          'dev acc',round(sum(z['correct'] for z in dev)/len(dev),3),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['bf16','nvfp4'])
    p.add_argument('--model',type=Path,required=True)
    args=p.parse_args()
    out=ROOT
    tag=out/f'{args.mode}-steps.jsonl'
    for f in [tag,out/f'{args.mode}-predictions.jsonl']:
        if f.exists(): raise FileExistsError(f)
    torch.manual_seed(SEED)
    SEEDS.seed(SEED)
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    labels=[tok.encode(' '+v,add_special_tokens=False) for v in ('Left','Right')]
    assert all(len(v)==1 for v in labels)
    letters=torch.tensor([v[0] for v in labels],device='mps')
    rows=[json.loads(l) for l in (out/'cases.jsonl').read_text().splitlines()]
    for r in rows:
        r['token_ids']={g:tok.encode(s,add_special_tokens=False) for g,s in r['prompts'].items()}
        for g in r['prompts']:
            assert tok.encode(r['prompts'][g]+' '+('Left','Right')[r['gold'][g]],add_special_tokens=False)==r['token_ids'][g]+labels[r['gold'][g]]
    splits={s:[r for r in rows if r['split']==s] for s in ('train','dev','test')}
    schedule=make_schedule(splits['train'])
    stream_bytes=json.dumps([[(x['page'],g) for x,g in batch] for batch in schedule]).encode()
    print('loading',args.mode,flush=True)
    def load():
        return AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True)
    def eval_now(step):
        torch.mps.empty_cache()
        shadow=load().to('mps').eval()
        evaluate(shadow,model,step,args.mode,splits,letters,out)
        del shadow
        gc.collect()
        torch.mps.empty_cache()
    model=load().float().to('mps').train()
    had=torch.ones(1,1)
    for _ in range(4):
        had=torch.cat((torch.cat((had,had),1),torch.cat((had,-had),1)),0)
    n=wrap(model,args.mode,(had/4).to('mps'))
    opt=torch.optim.AdamW(model.parameters(),lr=2e-5,betas=(.9,.95),weight_decay=.01,foreach=False)
    meta=dict(mode=args.mode,seed=SEED,stream_sha256=hashlib.sha256(stream_bytes).hexdigest(),
              model_dir=args.model.name,model_sha256=hashlib.file_digest((args.model/'model.safetensors').open('rb'),'sha256').hexdigest(),
              params=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
              projection_count=n,torch=torch.__version__,letters=letters.tolist(),steps=STEPS,batch=BATCH)
    (out/f'{args.mode}-config.json').write_text(json.dumps(meta,indent=2)+'\n')
    t=time.monotonic()
    eval_now(0)
    print('initial evaluation seconds',round(time.monotonic()-t,1),flush=True)
    for step,batch in enumerate(schedule,1):
        tick=time.monotonic()
        lr=2e-5*min(1,step/8)
        opt.param_groups[0]['lr']=lr
        opt.zero_grad(set_to_none=True)
        total_loss = 0.0
        positions = 0
        for start in range(0, len(batch), 2):
            micro=batch[start:start+2]
            ids,pos=prepare_batch(micro,'mps')
            positions+=ids.numel()
            target=torch.tensor([labels[r['gold'][g]][0] for r,g in micro],device='mps')
            h=last_hidden(model,ids,pos)
            logits=F.linear(h.bfloat16(),model.lm_head.weight.bfloat16()).float()
            loss=F.cross_entropy(logits,target)/4
            loss.backward()
            total_loss+=loss.item()
            del logits,loss,h
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,foreach=False)
        opt.step()
        torch.mps.synchronize()
        rec=dict(step=step,train_nll=total_loss,grad_norm=norm.item(),lr=lr,sec=time.monotonic()-tick,
                 positions=positions,mps_gib=torch.mps.driver_allocated_memory()/2**30,input_tokens=sum(len(r['token_ids'][g]) for r,g in batch))
        assert math.isfinite(rec['train_nll']) and math.isfinite(rec['grad_norm'])
        append_json(tag,rec)
        del norm
        opt.zero_grad(set_to_none=True)
        torch.mps.empty_cache()
        if step==1 or step%16==0: print(args.mode,step,rec,flush=True)
        if step in CHECKS:
            eval_now(step)
    print('completed',args.mode,round(time.monotonic()-t,1),flush=True)

if __name__=='__main__':
    main()
