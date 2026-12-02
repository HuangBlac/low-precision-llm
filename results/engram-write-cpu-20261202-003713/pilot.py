"""CPU screening experiment. Run each arm once in a fresh output directory."""
import argparse
import hashlib
import json
import math
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "nanoGPT/baseline"))
from model import GPT, GPTConfig

SEED = 174438191
LENGTH, WIDTH, BATCH, STEPS = 64, 64, 4, 768
ARM = {
    "plain": ("none", False),
    "bf16_small": ("bf16", False),
    "shadow_small": ("shadow", False),
    "packed_small": ("packed", False),
    "bf16_large": ("bf16", True),
    "packed_large": ("packed", True),
}
SMALL_ROWS = (1021, 1031)
LARGE_ROWS = (5591, 5669)
LEVELS = torch.tensor([-3., -1., 1., 3.])
SHIFTS = torch.tensor([0, 2, 4, 6], dtype=torch.uint8)
DATA = ROOT / "results/2026-12-01-eco-l4-gate"


def pack(codes):
    four = codes.to(torch.uint8).reshape(-1, WIDTH // 4, 4)
    return (four << SHIFTS).sum(-1).to(torch.uint8)


def unpack(packed):
    return ((packed.unsqueeze(-1) >> SHIFTS) & 3).reshape(-1, WIDTH).long()


class Table:
    """One shared storage for the two disjoint hash heads, one AdaGrad scalar per row."""
    def __init__(self, kind, large, seed):
        self.kind = kind
        self.counts = LARGE_ROWS if large else SMALL_ROWS
        rows = sum(self.counts)
        init_gen = torch.Generator().manual_seed(seed + 1)
        self.round_gen = torch.Generator().manual_seed(seed + 2)
        codes = torch.randint(0, 4, (rows, WIDTH), generator=init_gen)
        self.acc = torch.zeros(rows, 1)
        self.master = (LEVELS[codes] / 128).bfloat16() if kind in ("bf16", "shadow") else None
        self.codes = pack(codes) if kind in ("packed", "shadow") else None
        self.scale = torch.full((rows, 1), 1 / 128.) if self.codes is not None else None
        self.pending = None
        if self.codes is not None:
            assert torch.equal(unpack(self.codes), codes)
        if self.master is not None and self.codes is not None:
            assert torch.equal(self.master.float(), LEVELS[unpack(self.codes)] * self.scale)

    def read(self, tokens):
        hist = F.pad(tokens, (2, 0))
        this, prev, older = hist[:, 2:], hist[:, 1:-1], hist[:, :-2]
        mixed = (this * 1000003) ^ (prev * 502001)
        bigram = mixed % self.counts[0]
        trigram = ((mixed ^ (older * 1009837)) % self.counts[1]) + self.counts[0]
        keys = torch.stack((bigram, trigram), -1)
        rows, inverse = torch.unique(keys, return_inverse=True)
        values = (self.master[rows].float() if self.codes is None else
                  LEVELS[unpack(self.codes[rows])] * self.scale[rows])
        if torch.is_grad_enabled():
            values.requires_grad_()
            self.pending = rows, values
        return values[inverse].flatten(-2)

    @torch.no_grad()
    def update(self, lr):
        rows, read = self.pending
        self.pending = None
        grad = read.grad
        acc = self.acc[rows] + grad.square().mean(1, keepdim=True)
        self.acc[rows] = acc
        start = self.master[rows].float() if self.master is not None else read.detach()
        target = start - lr * grad / (acc.sqrt() + 1e-8)
        if self.master is not None:
            self.master[rows] = target.bfloat16()
            target = self.master[rows].float()
        if self.codes is not None:
            scale = target.abs().amax(1, keepdim=True).clamp_min(1e-12) / 3
            index = ((target / scale + 3) / 2).clamp(0, 3)
            lo = index.floor()
            u = torch.rand(index.shape, generator=self.round_gen)
            new = lo + (u < index - lo)
            self.codes[rows] = pack(new)
            self.scale[rows] = scale

    def storage(self):
        return {k: a.untyped_storage().nbytes() for k in ("master", "codes", "scale", "acc")
                if (a := getattr(self, k)) is not None}


class MemoryRead(nn.Module):
    """One gated two-/three-gram lookup and causal depthwise convolution, before block 2."""
    def __init__(self):
        super().__init__()
        self.key = nn.Linear(2 * WIDTH, WIDTH, bias=False)
        self.value = nn.Linear(2 * WIDTH, WIDTH, bias=False)
        self.query_norm = nn.RMSNorm(WIDTH)
        self.key_norm = nn.RMSNorm(WIDTH)
        self.conv_norm = nn.RMSNorm(WIDTH)
        self.conv = nn.Conv1d(WIDTH, WIDTH, 3, dilation=3, groups=WIDTH, bias=False)
        nn.init.normal_(self.key.weight, std=0.02)
        nn.init.zeros_(self.value.weight)
        nn.init.zeros_(self.conv.weight)

    def forward(self, x, e):
        product = (self.query_norm(x) * self.key_norm(self.key(e))).sum(-1) / math.sqrt(WIDTH)
        gate = (product.sign() * product.abs().clamp_min(1e-6).sqrt()).sigmoid()
        v = gate.unsqueeze(-1) * self.value(e)
        conv_in = F.pad(self.conv_norm(v).transpose(1, 2), (6, 0))
        return v + F.silu(self.conv(conv_in).transpose(1, 2))


def losses(model, memory, table, tokens, starts):
    ix = starts[:, None] + torch.arange(LENGTH)
    x, y = tokens[ix], tokens[ix + 1]
    h = model.transformer.wte(x) + model.transformer.wpe(torch.arange(LENGTH))
    h = model.transformer.h[0](h)
    if table is not None:
        h = h + memory(h, table.read(x))
    h = model.transformer.h[1](h)
    logits = model.lm_head(model.transformer.ln_f(h))
    return F.cross_entropy(logits.transpose(1, 2), y, reduction="none").mean(1)


def read_split(split):
    path = DATA / (split + ".npy")
    manifest = json.loads((DATA / "manifest.json").read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["splits"][split]["sha256"]
    arr = np.load(path)
    starts = np.arange(0, len(arr) - LENGTH, LENGTH)
    docs = np.r_[0, np.cumsum(arr == 1, dtype=np.int64)]
    starts = starts[docs[starts] == docs[starts + LENGTH]]
    return torch.from_numpy(arr.astype("int64")), starts, docs[starts]


def run(arm, out, seed):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    train, eligible, _ = read_split("train")
    valid, eligible_val, docs = read_split("validation")
    train_ix = np.random.default_rng(seed).permutation(eligible)[:STEPS * BATCH]
    chosen = np.random.default_rng(seed + 4).choice(len(eligible_val), 256, replace=False)
    val_ix = torch.tensor(eligible_val[chosen])
    model = GPT(GPTConfig(n_layer=2, n_head=4, n_embd=WIDTH, block_size=LENGTH,
                          vocab_size=32000, dropout=0, bias=False))
    kind, large = ARM[arm]
    memory = None if kind == "none" else MemoryRead()
    table = None if kind == "none" else Table(kind, large, seed)
    params = list(model.parameters()) + ([] if memory is None else list(memory.parameters()))
    opt = torch.optim.AdamW(params, lr=.0015, betas=(.9, .98), weight_decay=.01)
    result = dict(arm=arm, seed=seed, torch=str(torch.__version__), platform=platform.platform(),
                  n_steps=STEPS, train_targets=STEPS*BATCH*LENGTH, n_val_windows=len(chosen),
                  validation_doc_ids=docs[chosen].tolist(), validation_starts=val_ix.tolist(),
                  training_start_hash=hashlib.sha256(train_ix.tobytes()).hexdigest(),
                  trainable_dense_params=sum(p.numel() for p in params),
                  table_rows=0 if table is None else sum(table.counts),
                  table_bytes={} if table is None else table.storage(), evals=[])
    with torch.no_grad():
        result["initial_nll"] = float(losses(model, memory, table, valid, val_ix[:4]).mean())
    train_seconds = 0.
    for step, start in enumerate(torch.tensor(train_ix).reshape(-1, BATCH), 1):
        t = time.perf_counter()
        factor = min(1., step/32) if step <= 384 else .2 + .4 * (1 + math.cos(math.pi*(step-384)/(STEPS-384)))
        opt.param_groups[0]["lr"] = .0015 * factor
        opt.zero_grad(set_to_none=True)
        loss = losses(model, memory, table, train, start).mean()
        loss.backward()
        leaves = [] if table is None else [table.pending[1]]
        torch.nn.utils.clip_grad_norm_(params + leaves, 1., error_if_nonfinite=True)
        opt.step()
        if table is not None:
            table.update(.012 * factor)
        train_seconds += time.perf_counter() - t
        if step in (256, 512, 768):
            with torch.no_grad():
                values = torch.cat([losses(model, memory, table, valid, v) for v in val_ix.split(BATCH)])
            assert values.isfinite().all()
            result["evals"].append(dict(step=step, nll=values.double().mean().item(), windows=values.tolist()))
            print(arm, step, result["evals"][-1]["nll"], flush=True)
    result.update(train_seconds=train_seconds, peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARM)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run(args.arm, args.out, args.seed)
