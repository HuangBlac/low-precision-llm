"""Exploratory comparisons. Run from repository root with the existing local checkpoints."""
import sys, json
from pathlib import Path
import torch, numpy as np
sys.path[:0]=[str(Path.cwd()),str(Path.cwd()/'scripts/eval')]
from m1_topk_score import grouped
torch.set_num_threads(4)
out=Path(sys.argv[1])
out.mkdir(exist_ok=False)
metrics={"kind":"exploratory, different prefixes, backends and recipes", "seed":174438191, "torch":torch.__version__, "sets":{}}
torch.manual_seed(metrics['seed'])

def compare(name,p,q):
    acc=[]
    for a,b in zip(p.split(16),q.split(16)):
        a=a.double().numpy()
        b=b.double().numpy()
        s=grouped(a,b)
        probs=np.exp(a-a.max(1,keepdims=True))
        probs/=probs.sum(1,keepdims=True)
        tail=1-np.partition(probs,-128,axis=1)[:,-128:].sum(1)
        for j in range(len(a)):
            acc.append(dict({k:float(v[j]) for k,v in s.items()},p_tail=float(tail[j])))
    full=sum(r['full'] for r in acc)
    summary=dict(n=len(acc),mean_full_kl=full/len(acc),mean_p_tail=np.mean([r['p_tail'] for r in acc]),
                 retained={str(k):sum(r[str(k)] for r in acc)/full for k in (8,32,128,512)})
    metrics['sets'][name]=summary
    print(name,summary,flush=True)
    (out/(name+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in acc))
    
for label,folder in [('pivot','v03-phase2b-diagnostics'),('selected40','40-first-error-replay')]:
    base=Path('results/2026-12-11-'+folder)
    def read(arm):
        return torch.load(base/'logits'/(arm+'.pt'),map_location='cpu',weights_only=True)
    p=read('bf16')
    for arm in ['w3','signed','random_174438191']:
        name=label+'_'+arm
        compare(name,p,read(arm))
        if label=='pivot':
            old=json.loads((base/'kl-summary.json').read_text())['arms'][arm]['kl']['mean']
            assert abs(metrics['sets'][name]['mean_full_kl']-old)<1e-10
old=json.loads(Path('results/2026-12-14-m1-topk/metrics.json').read_text())['token_weighted']
metrics['short4B']=old
from src.qwen_w8.evaluate_w8 import replace_projections
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers,pyarrow.parquet as pq
metrics["transformers"]=transformers.__version__
cache=Path.home()/'.cache/qwen-w8-eval'
rev="060db6499f32faf8b98477b0a26969ef7d8b9987"
metrics["base"]="Qwen2.5-0.5B Base "+rev
tok=AutoTokenizer.from_pretrained(cache/rev,local_files_only=True)
wiki=tok('\n\n'.join(pq.read_table(cache/'wikitext2-test.parquet',columns=['text'])['text'].to_pylist()),add_special_tokens=False)['input_ids']
assert len(wiki)==299078,len(wiki)
inputs={'w8_wiki':[wiki[i*512:i*512+48] for i in range(16)],'w8_math':[]}
model=AutoModelForCausalLM.from_pretrained(cache/rev,local_files_only=True,dtype=torch.bfloat16,attn_implementation='eager').eval().to('mps')
@torch.inference_mode()
def run():
    for row in map(json.loads,open('results/2026-12-13-m1-cpu-smoke/references.jsonl')):
        ids=tok(row['problem']+'\n\nSolution:',return_tensors='pt',add_special_tokens=False).input_ids.to('mps')
        y=model.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=16,min_new_tokens=16,do_sample=True,temperature=.6,top_k=20,top_p=.95,pad_token_id=tok.eos_token_id)
        assert y.shape[1]==ids.shape[1]+16
        inputs['w8_math'].append(y[0].tolist())
    (out/'sequences.json').write_text(json.dumps(inputs))
    def scores(key):
        return torch.cat([model(torch.tensor([ids[:-1]],device='mps'),use_cache=False,logits_to_keep=16).logits[0].cpu() for ids in inputs[key]])
    base={k:scores(k) for k in inputs}
    model.cpu()
    metrics['n_int8_projections']=replace_projections(model)
    model.to('mps')
    for key in inputs:
        compare(key,base[key],scores(key))
run()
(out/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
