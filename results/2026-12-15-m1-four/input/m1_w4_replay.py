"""vLLM 0.34 single-GPU prefill observation for the M1 W4 comparison.

The normal prompt logprob path computes raw logits for every input row.
Tap that function without altering its return. Exactly one request at a time.
"""
import math
from pathlib import Path

import torch


def compare_logits(reference, candidate, token_ids, k=128):
    """KL(reference || candidate) at T=1. Resolve reference ties by token ID."""
    if reference.ndim != 2 or reference.shape != candidate.shape or not 0 < k < reference.size(1):
        raise ValueError("bad shape or k")
    lp = torch.log_softmax(reference.double(), -1)
    lq = torch.log_softmax(candidate.double(), -1)
    ids = torch.argsort(reference, dim=-1, descending=True, stable=True)[:, :k].contiguous()
    full = (lp.exp() * (lp - lq)).sum(1)

    def reduce(logp):
        head = logp.gather(1, ids)
        tail = logp.scatter(1, ids, -torch.inf).logsumexp(1, keepdim=True)
        return torch.cat([head, tail], 1)

    a, b = reduce(lp), reduce(lq)
    approx = (a.exp() * (a - b)).sum(1)
    gold = token_ids.reshape(-1, 1)
    if len(gold) != len(lp):
        raise ValueError("target count")
    return torch.stack([approx, full, a[:, -1].exp(), b[:, -1].exp(),
                        lp.gather(1, gold).flatten(), lq.gather(1, gold).flatten(),
                        reference.argmax(1), candidate.argmax(1)], dim=1)


def scored_span(offset, length, n, t):
    """Return offset within a prefill chunk and within generated targets."""
    first, stop = max(offset, n - 1), min(offset + length, n - 1 + t)
    return first - offset, first - (n - 1), max(0, stop - first)


class Observation:
    def __init__(self, file, mode, n, tokens, vocab=151936):
        self.file, self.mode = Path(file), mode
        self.n, self.t = n, len(tokens)
        self.tokens = tokens
        self.count = 0
        self.values = []
        self.vocab = vocab
        if mode == "write":
            self.fp = self.file.open("xb")
        else:
            self.fp = self.file.open("rb")
            if self.file.stat().st_size != self.vocab * 2 * self.t:
                raise ValueError("reference cache size mismatch")

    def collect(self, raw, offset):
        pos, step, size = scored_span(offset, len(raw), self.n, self.t)
        if not size:
            return
        if step != self.count or raw.shape[1] != self.vocab:
            raise ValueError((step, self.count, raw.shape))
        for j in range(0, size, 48):
            q = raw[pos+j:pos+min(j+48, size)]
            ids = torch.tensor(self.tokens[step+j:step+j+len(q)], device=q.device, dtype=torch.long)
            if self.mode == "write":
                bf = q.bfloat16()
                if not torch.equal(q, bf.to(q.dtype)) or not torch.isfinite(q).all().item():
                    raise ValueError("cannot store raw reference losslessly")
                self.fp.write(bf.contiguous().view(torch.uint16).cpu().numpy().tobytes())
                lp = q.double().log_softmax(-1)
                measures = torch.stack([q.argmax(1), lp.gather(1, ids[:, None]).flatten(),
                                        lp.amax(1)], dim=1)
            else:
                buf = bytearray(self.fp.read(len(q)*self.vocab*2))
                p = torch.frombuffer(buf, dtype=torch.bfloat16).reshape(q.shape).to(q.device)
                measures = compare_logits(p, q, ids)
            self.values.extend(measures.cpu().tolist())
            self.count += len(q)

    def finish(self):
        self.fp.close()
        if self.count != self.t or not all(math.isfinite(x) for r in self.values for x in r):
            raise ValueError((self.mode, self.count, self.t))
        if self.mode != "write":
            for approx, full, *_ in self.values:
                if min(approx, full) < -1e-8 or approx > full + 1e-5:
                    raise ValueError((approx, full))
        return self.values


class W4Capture:
    """vLLM worker extension, invoked only for scoring, never for free generation."""
    def m1_begin(self, path, mode, n, tokens):
        worker = self.model_runner.prompt_logprobs_worker
        if hasattr(worker, '_m1_capture'):
            raise RuntimeError("prior capture still active")
        observer = Observation(path, mode, n, tokens)
        original = worker.compute_prompt_logprobs

        def capture(logits_fn, hidden_states, input_batch, *args, **kwargs):
            if len(input_batch.req_ids) != 1:
                raise ValueError("only singleton replay is allowed")
            start = int(input_batch.num_computed_prefill_tokens_np[0])
            offset = start

            def observed_logits(hidden):
                nonlocal offset
                raw = logits_fn(hidden)
                observer.collect(raw, offset)
                offset += len(raw)
                return raw
            result = original(observed_logits, hidden_states, input_batch, *args, **kwargs)
            if offset != start + int(input_batch.num_scheduled_tokens[0]):
                raise ValueError("prefill logits did not cover the scheduled positions")
            return result

        worker._m1_capture = (original, observer)
        worker.compute_prompt_logprobs = capture
        torch.cuda.reset_peak_memory_stats()
        return True

    def m1_end(self):
        worker = self.model_runner.prompt_logprobs_worker
        worker.compute_prompt_logprobs, observer = worker._m1_capture
        del worker._m1_capture
        return dict(values=observer.finish(), peak_bytes=torch.cuda.max_memory_allocated())

    def m1_inspect(self):
        from collections import Counter
        model = self.get_model()
        methods = Counter()
        for layer in model.modules():
            method = getattr(layer, "quant_method", None)
            if method is None:
                continue
            scheme = getattr(layer, "scheme", None)
            kernel = getattr(scheme, "kernel", None)
            methods["/".join(type(v).__name__ for v in (method, scheme, kernel) if v is not None)] += 1
        return dict(methods=dict(methods), device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                    cuda=torch.version.cuda, model=type(model).__name__)
