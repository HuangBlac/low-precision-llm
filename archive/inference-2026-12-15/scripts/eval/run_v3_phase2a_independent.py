"""Replay prospective Phase 2A candidates and generate original-prefix samples."""
import argparse
from hashlib import sha256
from itertools import chain
import json
import math
from pathlib import Path
import sys
from time import perf_counter

SEEDS=(174438191,135725581)
POSITIONS=('pivot','normal')
MODES=('native-bf16','native-w3','eager-bf16','eager-w3')
SAMPLE={'temperature':0.6,'top_p':0.95,'top_k':20}

def read_rows(path):
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    ids={(row['problem_id'],row['position_type']) for row in rows}
    assert len(ids)==len(rows)
    for row in rows:
        prefix=row['input_token_ids']
        assert sha256(json.dumps(prefix).encode()).hexdigest()==row['input_sha256']
        assert row['position_type'] in POSITIONS and prefix
        assert set(row['candidate_token_ids'])=={'correct','wrong'}
        assert all(set(x) and all(isinstance(t,int) and t>=0 for t in x)
                   for x in chain.from_iterable(row['candidate_token_ids'].values()))
    assert all((row['problem_id'],other) in ids for row in rows for other in POSITIONS)
    return rows

def batches(data,size):
    for start in range(0,len(data),size):
        yield data[start:start+size]

def native_scores(engine, prepared, batch):
    from vllm import SamplingParams
    params=SamplingParams(max_tokens=1,temperature=0,prompt_logprobs=2)
    for part in batches(prepared,batch):
        outputs=engine.generate([{'prompt_token_ids':ids} for _,_,_,_,ids in part],params,use_tqdm=False)
        for (_,_,_,start,ids),output in zip(part,outputs,strict=True):
            assert list(output.prompt_token_ids)==ids
            steps=[]
            for idx in range(start,len(ids)):
                candidates=output.prompt_logprobs[idx]
                target=ids[idx]
                rank=sorted(candidates.items(),key=lambda pair:pair[1].logprob,reverse=True)[:2]
                steps.append({'token_id':target,'lp':float(candidates[target].logprob),
                              'top2':[(token,float(value.logprob)) for token,value in rank]})
            yield steps

def eager_scores(model, prepared):
    import torch
    resid=[]
    layer=model.model.layers[-1]
    hook=layer.post_attention_layernorm.register_forward_pre_hook(
        lambda _,inputs:resid.append(inputs[0].float().norm(dim=-1).squeeze(0).tolist()))
    try:
        with torch.inference_mode():
            for _,_,_,start,ids in prepared:
                resid.clear()
                given=torch.tensor([ids[:-1]],device='cuda')
                logits=model(given,use_cache=False).logits[0,start-1:].float()
                lps=logits.log_softmax(dim=-1)
                top_lps,top_ids=lps.topk(2,dim=-1)
                tgts=torch.tensor(ids[start:],device='cuda')
                scores=lps.gather(1,tgts[:,None]).squeeze(1).tolist()
                entropies=-(lps.exp()*lps).sum(dim=-1)
                yield [{'token_id':token,'lp':lp,'top2':list(zip(ts,vs)),'entropy':entropy,
                        'residual_l2_mean':sum(resid[0][:start+i])/(start+i)}
                       for i,(token,lp,ts,vs,entropy) in enumerate(zip(
                           ids[start:],scores,top_ids.tolist(),top_lps.tolist(),entropies.tolist(),strict=True))]
    finally:
        hook.remove()

def native_free(engine, rows, batch, seed, max_tokens):
    from vllm import SamplingParams
    params=SamplingParams(max_tokens=max_tokens,seed=seed,skip_special_tokens=False,**SAMPLE)
    for part in batches(rows,batch):
        outputs=engine.generate([{'prompt_token_ids':row['input_token_ids']} for row in part],
                                params,use_tqdm=False)
        for row,output in zip(part,outputs,strict=True):
            assert row['input_token_ids']==list(output.prompt_token_ids)
            result=output.outputs[0]
            yield row,list(result.token_ids),result.text,result.finish_reason

def eager_free(model,tok,rows,batch,seed,max_tokens):
    import torch
    torch.manual_seed(seed)
    pad=tok.eos_token_id
    eos=model.generation_config.eos_token_id
    stops=set(eos if isinstance(eos,list) else [eos])
    with torch.inference_mode():
        for part in batches(rows,batch):
            ids=[row['input_token_ids'] for row in part]
            width=max(map(len,ids))
            inp=torch.tensor([[pad]*(width-len(x))+x for x in ids],device='cuda')
            mask=torch.tensor([[0]*(width-len(x))+[1]*len(x) for x in ids],device='cuda')
            gens=model.generate(inp,attention_mask=mask,do_sample=True,max_new_tokens=max_tokens,
                                pad_token_id=pad,**SAMPLE)
            for row,tokens in zip(part,gens[:,width:].tolist(),strict=True):
                end=next((i for i,t in enumerate(tokens) if t in stops),None)
                state='stop' if end is not None else 'length'
                tokens=tokens if end is None else tokens[:end]
                yield row,tokens,tok.decode(tokens,skip_special_tokens=False),state

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('backend',choices=MODES)
    parser.add_argument('--base',required=True)
    parser.add_argument('--w3',required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--manifest-sha256',required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--repo',type=Path,required=True)
    parser.add_argument('--batch',type=int,default=32)
    parser.add_argument('--max-tokens',type=int,default=256)
    parser.add_argument('--smoke-questions',type=int)
    args=parser.parse_args()
    sys.path.insert(0,str(args.repo/'scripts/eval'))
    actual_manifest=sha256(args.manifest.read_bytes()).hexdigest()
    if actual_manifest!=args.manifest_sha256:
        parser.error(f'Manifest hash differs: {actual_manifest}')
    rows=read_rows(args.manifest)
    if args.smoke_questions:
        rows=rows[:args.smoke_questions*2]
    prepared=[(r,label,i,len(prefix),prefix+ids)
              for r in rows for prefix in [r['input_token_ids']]
              for label,candidates in r['candidate_token_ids'].items() for i,ids in enumerate(candidates)]
    free_rows=[row for row in rows if row['position_type']=='pivot']
    w3=args.backend.endswith('-w3')
    native=args.backend.startswith('native')
    checkpoint=args.w3 if w3 else args.base
    print('starting',args.backend,'questions',len(free_rows),flush=True)
    start=perf_counter()
    if native:
        from run_v3_phase1_behavior import build_engine
        engine=build_engine('w3a16_gptq_cot' if w3 else 'bf16',args.base,checkpoint,18432,SEEDS[0])
        scores=native_scores(engine,prepared,args.batch)
    else:
        import torch
        from transformers import AutoConfig,AutoModelForCausalLM,AutoTokenizer
        config=AutoConfig.from_pretrained(checkpoint)
        if w3:
            config.quantization_config={**config.quantization_config,'dequantize':True}
        model=AutoModelForCausalLM.from_pretrained(checkpoint,config=config,
                    dtype=torch.bfloat16,attn_implementation='eager',device_map={'':'cuda'}).eval()
        last=model.model.layers[-1]
        for projection in (last.mlp.gate_proj,last.self_attn.q_proj):
            assert projection.weight.dtype==torch.bfloat16 and projection.weight.ndim==2 and projection.weight.is_cuda
        tok=AutoTokenizer.from_pretrained(args.base)
        scores=eager_scores(model,prepared)
    loaded=perf_counter()
    records=[]
    for (row,label,i,_,_),steps in zip(prepared,scores,strict=True):
        total=sum(t['lp'] for t in steps)
        assert math.isfinite(total) and steps
        records.append(dict(problem_id=row['problem_id'],position_type=row['position_type'],
                            input_sha256=row['input_sha256'],label=label,index=i,
                            total_logp=total,mean_logp=total/len(steps),tokens=steps))
    args.out.mkdir(exist_ok=True,parents=True)
    payload={'backend':args.backend,'load_seconds':loaded-start,'replay_seconds':perf_counter()-loaded,
             'manifest_sha256':actual_manifest,'records':records}
    with (args.out/(args.backend+'.json')).open('x') as out:
        json.dump(payload,out)
    print('scored',len(records),flush=True)
    if w3 or native:
        with (args.out/(args.backend+'-free.jsonl')).open('x') as out:
            for seed in SEEDS:
                values=(native_free(engine,free_rows,args.batch,seed,args.max_tokens) if native else
                        eager_free(model,tok,free_rows,min(args.batch,16),seed,args.max_tokens))
                for row,tokens,output,finish in values:
                    prediction=dict(problem_id=row['problem_id'],input_sha256=row['input_sha256'],
                                    position_type=row['position_type'],seed=seed,token_ids=tokens,
                                    output=output,finish_reason=finish)
                    out.write(json.dumps(prediction,ensure_ascii=False)+'\n')
                    out.flush()
                print('free samples',len(free_rows),'seed',seed,flush=True)

if __name__=='__main__':
    main()
