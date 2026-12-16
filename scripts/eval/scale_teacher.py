"""Stratify a fixed budget across all W3 completions, retaining their causal context."""
import random
from pathlib import Path
import torch
import run_aime_baseline as aime
from scale_success import records
from scale_objectives import token_loss


def select_positions(rows, budget, seed=174438191):
    lengths = [len(r['pos']) for r in rows]
    total = sum(lengths)
    if not 0 < budget <= total or not all(lengths):
        raise ValueError('invalid budget or empty sequence')
    quotas = [n * budget // total for n in lengths]
    for i in sorted(range(len(rows)), key=lambda i: -(lengths[i]*budget % total))[:budget-sum(quotas)]:
        quotas[i] += 1
    if not min(quotas):
        raise ValueError('insufficient budget to cover each sequence')
    rng = random.Random(seed)
    chosen = [dict(problem_id=r['problem_id'], prompt=r['prompt'], pos=r['pos'],
                   positions=sorted(rng.sample(range(n),k)))
              for r,n,k in zip(rows,lengths,quotas,strict=True)]
    rng.shuffle(chosen)
    return chosen


def sampled_kl(model,teacher,r):
    prompt=r['prompt']
    ids=torch.tensor(prompt+r['pos'],device=model.device,dtype=torch.long)
    idx=torch.tensor(r['positions'],device=model.device,dtype=torch.long)+len(prompt)
    def hidden(net):
        h=net.model(input_ids=ids[None,:-1],use_cache=False).last_hidden_state
        return h[0].index_select(0,idx-1)
    with torch.no_grad():
        th=hidden(teacher)
    return token_loss(hidden(model),model.lm_head,ids[idx],th,teacher.lm_head)


def train_teacher(model,groups,rows,teacher,log,steps=30):
    params=[m.u for m in groups.values()]
    assert {id(p) for p in params}=={id(p) for p in model.parameters() if p.requires_grad}
    assert all(not p.requires_grad for p in teacher.parameters())
    opt=torch.optim.Adam(params,lr=.001)
    from train_w3_scale import LOW,HIGH
    for epoch in range(2):
        for j in range(steps):
            start=j*len(rows)//steps
            batch=rows[start:(j+1)*len(rows)//steps]
            nt=sum(len(r['positions']) for r in batch)
            opt.zero_grad(set_to_none=True)
            metrics=[]
            for r in batch:
                loss=sampled_kl(model,teacher,r)
                count=len(r['positions'])
                (loss*(count/nt)).backward()
                metrics.append(dict(id=r['problem_id'],scored=count,kl=float(loss.detach())))
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            if not norm or any(p.grad is None for p in params):
                raise RuntimeError('missing gradient')
            opt.step()
            with torch.no_grad():
                for p in params:
                    p.clamp_(LOW,HIGH)
            log(dict(epoch=epoch,offset=start,norm=float(norm),batch=metrics))


if __name__=='__main__':
    import sys
    source=Path(sys.argv[1])
    dest=Path(sys.argv[2])
    rows=records(source)
    pos=aime.read_rows(dest/'positive.jsonl')
    budget=sum(len(r['pos']) for r in pos)
    assert len(rows)==256 and len(pos)==118 and budget==738936
    assert {r['problem_id'] for r in pos}=={r['problem_id'] for r in rows if r['correct']}
    selected=select_positions(rows,budget)
    assert sum(len(r['positions']) for r in selected)==budget
    if (dest/'kl.jsonl').exists():
        raise FileExistsError(dest/'kl.jsonl')
    aime.write_rows(dest/'kl.jsonl',selected)
