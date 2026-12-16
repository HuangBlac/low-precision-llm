"""Offline M1 implementation check only. No production recipe scores."""
import argparse
import hashlib
import json
from pathlib import Path
import signal

import torch
import transformers
from safetensors import safe_open
from transformers import AutoModelForCausalLM
from phase2b_prefix_kl import unpack_function


def scores(ref, alt, k=128):
    if ref.shape != alt.shape or ref.ndim != 2 or not 0 < k < ref.shape[-1]:
        raise ValueError("Invalid logit shapes")
    ids = ref.topk(k, dim=-1).indices

    def reduce(logits):
        lp = logits.double().log_softmax(-1)
        tail = lp.scatter(1, ids, -torch.inf).logsumexp(-1, keepdim=True)
        return lp, torch.cat((lp.gather(1, ids), tail), dim=1)

    p, pc = reduce(ref)
    q, qc = reduce(alt)
    return (pc.exp() * (pc - qc)).sum(-1), (p.exp() * (p - q)).sum(-1)


def install_w3(model, path, wheel):
    unpack = unpack_function(wheel)
    with safe_open(str(path), framework="pt") as q:
        names = [s.removesuffix(".weight_packed") for s in q.keys() if s.endswith(".weight_packed")]
        if len(names) != 252 or any(s.endswith("weight_zero_point") for s in q.keys()):
            raise ValueError("Expected symmetric Qwen3-4B W3")
        for name in q.keys():
            if name.endswith(".weight"):
                model.get_parameter(name).copy_(q.get_tensor(name))
        for name in names:
            packed = q.get_tensor(name + ".weight_packed")
            scale = q.get_tensor(name + ".weight_scale")
            weight = model.get_submodule(name).weight
            if list(weight.shape) != q.get_tensor(name + ".weight_shape").tolist():
                raise ValueError(name)
            for lo in range(0, len(weight), 256):
                sl = slice(lo, lo + 256)
                w = unpack(packed[sl], 3, (len(packed[sl]), weight.shape[1]))
                weight[sl].copy_((w.reshape(len(w), -1, 128) * scale[sl, :, None]).reshape_as(w))


@torch.inference_mode()
def run(args):
    signal.alarm(1200)
    torch.set_num_threads(4)
    torch.manual_seed(20261213)
    raw = args.refs.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "d21dedac7ba508acc1dd28429b4c50ce2d26d9db0a0fcb1163c9ec37c760e155":
        raise ValueError("Wrong reference file")
    quant = args.release / "checkpoints/w3a16_gptq_cot/model.safetensors"
    with quant.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != "5b38e06e2d6278ff012c8d41fc8d55258667f47dc0d0ba150d587780ff4c5086":
            raise ValueError("W3 hash mismatch")
    model = AutoModelForCausalLM.from_pretrained(args.release / "assets/Qwen3-4B",
            dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True).eval()
    args.out.mkdir(parents=True, exist_ok=False)

    def replay(sequence, n):
        return model(sequence[:, :-1], use_cache=False).logits[0, n-1:].float().clone()

    batch = []
    for line in raw.splitlines()[:2]:
        row = json.loads(line)
        prompt = torch.tensor([row["prompt_token_ids"]])
        n = prompt.shape[1]
        g = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                           max_new_tokens=8, do_sample=True, temperature=0.6, top_k=20,
                           top_p=0.95, return_dict_in_generate=True, output_logits=True)
        seq = g.sequences
        ref = replay(seq, n)
        delta, _ = scores(ref, replay(seq, n))
        match = (ref[:3].argmax(-1) == torch.cat(g.logits[:3]).argmax(-1)).tolist()
        batch.append((row["problem_id"], seq, n, ref, delta, match))
        print(row["problem_id"], "BF16", match, flush=True)
    install_w3(model, quant, args.wheel)
    results = []
    for rid, seq, n, ref, delta, match in batch:
        kl, full = scores(ref, replay(seq, n))
        ok = (all(match) and len(kl) == seq.shape[1]-n and delta.abs().mean() <= 1e-6
              and torch.isfinite(kl).all() and torch.isfinite(full).all()
              and (kl >= -1e-8).all() and (kl <= full + 1e-5).all())
        results.append(dict(problem_id=rid, tokens=seq[0, n:].tolist(), top1_match=match,
                            self_kl_abs_mean=delta.abs().mean().item(), kl128=kl.tolist(),
                            full_kl=full.tolist(), passed=bool(ok)))
    report = dict(scope="CPU implementation check only", torch=torch.__version__,
                  transformers=transformers.__version__, seed=20261213, records=results,
                  passed=all(r["passed"] for r in results))
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print("passed", report["passed"])
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("refs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--release", type=Path, default=Path.home() /
                        ".local/share/low-precision-llm/releases/reasoning-a100-20261209")
    parser.add_argument("--wheel", type=Path, default=Path.home() /
                        ".local/share/gpu-env/releases/reasoning-quant-v1/wheels/compressed_tensors-0.20.1-py3-none-any.whl")
    run(parser.parse_args())
