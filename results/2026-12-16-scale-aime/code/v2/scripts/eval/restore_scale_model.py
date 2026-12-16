"""Rebuild a full W3 checkpoint and require the exact recorded training export digest."""
import argparse
import json
from pathlib import Path
import shutil
from safetensors import safe_open
from safetensors.torch import save_file
import torch
from train_w3_scale import BASE_SHA, sha


def restore(base, arm, out):
    name='model.safetensors'
    meta=json.loads((arm/'train.json').read_text())
    if sha(base/name)!=BASE_SHA or meta['base_sha256']!=BASE_SHA:
        raise ValueError('unrecognized initial W3')
    with safe_open(base/name,framework='pt') as src, safe_open(arm/'scales.safetensors',framework='pt') as patch:
        keys={k for k in src.keys() if k.endswith('.weight_scale')}
        if keys!=set(patch.keys()) or len(keys)!=252 or patch.metadata()['base_sha256']!=BASE_SHA:
            raise ValueError('wrong patch')
        tensors={k:src.get_tensor(k) for k in src.keys()}
        changed=0
        for k in keys:
            old,new=tensors[k],patch.get_tensor(k)
            assert old.shape==new.shape and old.dtype==new.dtype
            assert torch.all((new.float()/old.float()-1).abs()<=.020001)
            changed+=int((old!=new).sum())
            tensors[k]=new
        if changed!=meta['changed']:
            raise ValueError('change count mismatch')
        out.mkdir(parents=True,exist_ok=False)
        save_file(tensors,out/name,metadata=src.metadata())
    if sha(out/name)!=meta['sha256']:
        raise ValueError('reconstructed model digest mismatch')
    for p in base.iterdir():
        if p.is_file() and p.suffix not in ('.safetensors','.bin'):
            shutil.copyfile(p,out/p.name)
    print(arm,meta['sha256'],'verified')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for key in ('base','arm','out'):
        ap.add_argument(key,type=Path)
    a=ap.parse_args()
    restore(a.base,a.arm,a.out)
