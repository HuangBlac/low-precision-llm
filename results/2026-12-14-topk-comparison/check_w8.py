import json,sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
sys.path.insert(0,str(Path.cwd()))
from src.qwen_w8.evaluate_w8 import replace_projections
from verify import recompute_row
torch.set_num_threads(4)
folder=Path(sys.argv[1])
metrics=json.loads((folder/'metrics.json').read_text())
cache=Path.home()/'.cache/qwen-w8-eval'/metrics["base"].split()[-1]
model=AutoModelForCausalLM.from_pretrained(cache,local_files_only=True,dtype=torch.bfloat16,attn_implementation='eager').eval().to('mps')
inputs=json.loads((folder/'sequences.json').read_text())
@torch.inference_mode()
def run():
    def score(key):
        return torch.cat([model(torch.tensor([ids[:-1]],device='mps'),use_cache=False,logits_to_keep=16).logits[0].cpu() for ids in inputs[key]])
    base={k:score(k) for k in inputs}
    model.cpu()
    assert replace_projections(model)==168
    model.to('mps')
    for key in inputs:
        expected=[json.loads(x) for x in (folder/(key+'.jsonl')).read_text().splitlines()]
        alt=score(key)
        assert alt.shape==base[key].shape==(256,151936) and len(expected)==256
        worst=0.
        for p,q,v in zip(base[key],alt,expected):
            check=recompute_row(p,q)
            for k in ['full','8','128']:
                err=abs(v[k]-check['full' if k=='full' else f'top{k}_plus_tail'])
                worst=max(err,worst)
        print(key, 'max abs error',worst,flush=True)
        assert worst<1e-7
run()
