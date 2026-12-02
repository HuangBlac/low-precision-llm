"""Lossless per-tensor XOR updates between A E4M3 evaluation packages."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

FORMAT = "volta-e4m3-eval-operands-xor-v1"


def flatten(package):
    tensors = {f"model:{name}": tensor for name, tensor in package["model"].items()}
    for name, pair in package["projection_codes"].items():
        tensors[f"codes:{name}"], tensors[f"scale:{name}"] = pair
    return tensors


def bytes_view(tensor):
    return tensor.contiguous().view(torch.uint8).reshape(-1)


def digest(tensors):
    h = hashlib.sha256()
    for name, tensor in sorted(tensors.items()):
        header = json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode()
        h.update(len(header).to_bytes(4, "little"))
        h.update(header)
        h.update(memoryview(bytes_view(tensor).numpy()))
    return h.hexdigest()


def create_delta(base, updated):
    before, after = flatten(base), flatten(updated)
    if base["signature"] != updated["signature"] or base["seed"] != updated["seed"]:
        raise ValueError("Mismatched evaluation provenance")
    if before.keys() != after.keys():
        raise ValueError("Different tensor keys")
    for name in before:
        if before[name].shape != after[name].shape or before[name].dtype != after[name].dtype:
            raise ValueError(f"Mismatched tensor layout: {name}")
    return {
        "format": FORMAT,
        "base_step": base["step"],
        "base_sha256": digest(before),
        "target_sha256": digest(after),
        "target_metadata": {k: v for k, v in updated.items() if k not in ("model", "projection_codes")},
        "xor": {k: bytes_view(before[k]).bitwise_xor(bytes_view(after[k])) for k in before},
    }


def restore_delta(base, delta):
    before = flatten(base)
    if delta["format"] != FORMAT or base["step"] != delta["base_step"] or digest(before) != delta["base_sha256"]:
        raise ValueError("Wrong base evaluation package")
    if delta["xor"].keys() != before.keys():
        raise ValueError("Delta tensor keys do not match base")
    tensors = {
        k: bytes_view(tensor).bitwise_xor(delta["xor"][k]).view(tensor.dtype).reshape(tensor.shape)
        for k, tensor in before.items()
    }
    if digest(tensors) != delta["target_sha256"]:
        raise ValueError("Restored evaluation tensor hash mismatch")
    package = dict(delta["target_metadata"])
    package["model"] = {name: tensors[f"model:{name}"] for name in base["model"]}
    package["projection_codes"] = {
        name: (tensors[f"codes:{name}"], tensors[f"scale:{name}"])
        for name in base["projection_codes"]
    }
    return package


def load(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("make", "restore"))
    parser.add_argument("base", type=Path)
    parser.add_argument("updated", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    base, updated = load(args.base), load(args.updated)
    if args.action == "make":
        result = create_delta(base, updated)
        restored = restore_delta(base, result)
        assert digest(flatten(restored)) == digest(flatten(updated))
        print(json.dumps({"base_tensor_sha256":result["base_sha256"],
                          "final_tensor_sha256":result["target_sha256"],
                          "base_step":base["step"],"final_step":updated["step"]}),flush=True)
    else:
        result = restore_delta(base, updated)
        print(json.dumps({"final_tensor_sha256":digest(flatten(result)),
                          "final_step":result["step"]}),flush=True)
    torch.save(result, args.output)


if __name__ == "__main__":
    main()
