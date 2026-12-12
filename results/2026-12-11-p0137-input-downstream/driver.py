import sys
from pathlib import Path
import torch
from safetensors import safe_open
import run
# Two passes per background for the dependencies between crossed input donors.
with torch.inference_mode(),safe_open(str(run.quant),framework='pt') as q:
    for rest in ['B','Q']:
        m=run.make(rest,q);run.stage1(m,rest,q)
        if rest=='Q':run.prepare_local(m,rest,q)
        del m
        torch.mps.empty_cache()
    for rest in ['B','Q']:
        m=run.make(rest,q)
        if rest=='B':run.prepare_local(m,rest,q)
        run.local_matrix(m,rest,q)
        if rest=='Q':run.downstream(m,rest,q)
        run.grid(m,rest,q)
        del m
        torch.mps.empty_cache()
    m=run.make('B',q)
    run.downstream(m,'B',q)
