"""Read the self-contained final A evaluation archive on a machine with PyTorch."""
import io
import json
import zipfile
import hashlib
import numpy as np
import torch
from torch import nn
import volta_model
from eval_a import load_evaluation_model


def load_reference(path, mode="e4m3", device="cuda"):
    if mode not in ("e4m3","fp16"):
        raise ValueError("Use e4m3 or fp16")
    with zipfile.ZipFile(path) as archive:
        with archive.open("A-step640-e4m3.pt") as packed:
            state=torch.load(io.BytesIO(packed.read()),map_location="cpu",weights_only=True)
        model=volta_model.Model(32128,13,1664,13,4608)
        if mode=="e4m3":
            return load_evaluation_model(state,model,device).eval()
        weights=dict(state["model"])
        with zipfile.ZipFile(io.BytesIO(archive.read("fp16-projection-patch.zip"))) as patch:
            hashes=json.loads(patch.read("projection-sha256.json"))
            for name,(codes,scale) in state["projection_codes"].items():
                value=(codes.view(torch.float8_e4m3fn).float()*scale).half()
                bits=value.numpy().view("<u2")
                low=np.frombuffer(patch.read(name+".low"),"u1").astype("<u2")
                high=np.frombuffer(patch.read(name+".high"),"u1").astype("<u2")
                exact=bits+(low+(high<<8)).reshape(bits.shape)
                if hashlib.sha256(exact.tobytes()).hexdigest()!=hashes[name]:
                    raise ValueError("FP16 projection checksum mismatch: "+name)
                weights[name+".weight"]=torch.from_numpy(exact.view("<f2"))
                parent,_,child=name.rpartition(".")
                layer=model.get_submodule(name)
                setattr(model.get_submodule(parent),child,
                        nn.Linear(layer.in_features,layer.out_features,bias=False,dtype=torch.float16))
        model.load_state_dict(weights)
        return model.to(device).eval()
