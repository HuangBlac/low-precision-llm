"""Frozen-weight, within-problem short branch diagnostic. See 13-ONPTQ-signal.md."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import m1_w4_run as m1
import run_vllm_overthinking as old
from m1_w4_run import check, sha

SEED = 174438191
LIMIT = 16384
EOS = [151645, 151643]
VOCAB = 151936
STAGES = ('teacher', 'fork', 'consequence', 'solve')
PRED = 'predictions_w3a16_gptq_cot.jsonl'
HASHES = {
    'prompts.jsonl': 'cb2b3cbcb308d857f09bddc6089d4e5676bea7ab0c36e085679348d4e5334b31',
    PRED: '4cc740cc7ccd60d911b92b262107f3a866cc00ca98f45d8dfbe244cd28973b3f',
    'model.sha256': '5ad3de3a6369732946b1944606ace70ad4ed7e2bfdf3e6c7e821c87a69105b28',
    'cot.sha256': 'a9dd52e02e7e8625da813865b891c3cda2895a6d78c0c1173a28b2a0904d4308',
}


def inputs(root):
    src = root / 'input'
    for file, digest in HASHES.items():
        check(sha(src / file) == digest, file)
    data = {}
    for prompt, pred in zip(old.read_rows(src / 'prompts.jsonl'), old.read_rows(src / PRED), strict=True):
        pid = prompt['problem_id']
        check(pid == pred['problem_id'] and pid not in data, pid)
        ids = pred['token_ids'][:256]
        check(len(ids) == 256 and 151668 not in ids and len(prompt['prompt_token_ids']) <= 2048, pid)
        data[pid] = dict(problem_id=pid, prompt_token_ids=prompt['prompt_token_ids'], tokens=ids)
    check(len(data) == 64, 'questions')
    return data


def weights(root):
    for manifest, base in [('model.sha256', root), ('cot.sha256', root / 'w3a16_gptq_cot')]:
        for line in (root / 'input' / manifest).read_text().splitlines():
            digest, name = line.split('  ', 1)
            check(sha(base / name) == digest, name)


def js_kl(p, q):
    import torch
    lp, lq = p.double().log_softmax(-1), q.double().log_softmax(-1)
    lm = torch.logaddexp(lp, lq) - math.log(2)
    js = ((lp.exp() * (lp - lm)).sum(-1) + (lq.exp() * (lq - lm)).sum(-1)) / 2
    kl = (lp.exp() * (lp - lq)).sum(-1)
    check(torch.isfinite(kl).all() and js.min() >= -1e-10 and js.max() <= math.log(2) + 1e-10
          and kl.min() >= -1e-10, 'invalid divergence')
    return js.clamp_min(0), kl.clamp_min(0)


def local_scores(p, q, start=0):
    import torch
    js, kl = js_kl(p, q)
    r, top = p.argmax(-1), q.argmax(-1)
    rows = torch.arange(len(q), device=q.device)
    other = q.clone()
    other[rows, r] = -torch.inf
    c = other.argmax(-1)
    def margin(x):
        return x[rows, r].float() - x[rows, c].float()
    md, mq = margin(p), margin(q)
    scores = torch.stack((r, c, top, md, mq, js, kl), dim=1).tolist()
    result = []
    for pos, (ref, alt, best, d, w, j, k) in enumerate(scores, start):
        e = max(d - w, 0.)
        if max(ref, alt) < 151643 and (best != ref or e > 0):
            result.append(dict(pos=pos, R=int(ref), C=int(alt), mismatch=ref != best,
                               md=d, mq=w, e=e, js=j, kl=k))
    return result


def read_cache(path, n):
    import torch
    check(path.stat().st_size == n * VOCAB * 2, 'raw size')
    return torch.from_file(str(path), dtype=torch.bfloat16, size=n * VOCAB).view(n, VOCAB)


def prefix(row, fork, branch):
    return row['prompt_token_ids'] + row['tokens'][:fork['pos']] + [fork[branch]]


def short_rollout(engine, row, forks):
    from vllm import SamplingParams
    if not forks:
        return
    params = SamplingParams(max_tokens=4, temperature=0., seed=SEED, detokenize=False,
                            stop_token_ids=EOS)
    keys = [(f, b) for f in forks for b in ('R', 'C')]
    prompts = [dict(prompt_token_ids=prefix(row, f, b)) for f, b in keys]
    outputs = engine.generate(prompts, sampling_params=params, use_tqdm=False)
    for (f, b), item, query in zip(keys, outputs, prompts, strict=True):
        check(item.finished and item.prompt_token_ids == query['prompt_token_ids'], 'short prefix')
        gen = item.outputs[0]
        ids = list(gen.token_ids)
        check(0 < len(ids) <= 4 and gen.finish_reason in ('stop', 'length'), 'short generation')
        f['short_' + b] = ids
        if len(ids) < 4 or gen.finish_reason == 'stop' or any(i in EOS for i in ids):
            f['excluded'] = 'short_stop'


def first_stages(stage, engine, data, cache, out):
    import torch
    from m1_w4_run import observe
    from onptq_pair import pick
    elapsed = dict(replay=0., short_generate=0., branch_teacher=0.)
    errors, selection, candidates = [], [], []
    if stage == 'consequence':
        forks_by_id = {x['problem_id']: x['items'] for x in old.read_rows(out / 'forks.jsonl')}
    for idx, (pid, row) in enumerate(data.items()):
        path = cache / f'{idx}.raw'
        scratch = cache / 'scratch.raw'
        start = time.monotonic()
        if stage in ('teacher', 'fork'):
            dest = path if stage == 'teacher' else scratch
            _, diff, _ = observe(engine, dest, 'write', row)
            errors.append(diff)
            if stage == 'fork':
                p, q = read_cache(path, 256), read_cache(scratch, 256)
                forks = []
                for j in range(0, 256, 32):
                    forks.extend(local_scores(p[j:j+32].cuda(), q[j:j+32].cuda(), j))
                del p, q
                scratch.unlink()
                path.unlink()
                count = len(forks)
                forks = sorted(forks, key=lambda f: (-(f['e'] + f['js']), f['pos']))[:16]
            elapsed['replay'] += time.monotonic() - start
            if stage == 'fork':
                t = time.monotonic()
                short_rollout(engine, row, forks)
                elapsed['short_generate'] += time.monotonic() - t
                candidates.append(dict(problem_id=pid, n_eligible=count, items=forks))
        else:
            forks = forks_by_id[pid]
            valid = []
            for f in forks:
                if f.get('excluded'):
                    continue
                raw = []
                for b in ('R', 'C'):
                    req = dict(prompt_token_ids=prefix(row, f, b), tokens=f['short_' + b])
                    _, diff, _ = observe(engine, scratch, 'write', req)
                    errors.append(diff)
                    raw.append(read_cache(scratch, 4).cuda())
                    scratch.unlink()
                f['steps'] = js_kl(*raw)[0].tolist()
                f['a'] = math.fsum(f['steps']) / 4
                valid.append(f)
            pair = pick(valid)
            selection.append(dict(problem_id=pid, high=pair[0] if pair else None,
                                  low=pair[1] if pair else None))
            candidates.append(dict(problem_id=pid, items=forks))
            elapsed['branch_teacher'] += time.monotonic() - start
        print(stage, idx+1, pid, round(time.monotonic()-start, 3), flush=True)
    if stage == 'fork':
        old.write_rows(out / 'forks.jsonl', candidates)
    if stage == 'consequence':
        old.write_rows(out / 'candidates.jsonl', candidates)
        old.write_rows(out / 'selection.jsonl', selection)
        elapsed['selection_sha256'] = sha(out / 'selection.jsonl')
    elapsed['max_logp_error'] = max(errors, default=0.)
    return elapsed


def solve(engine, root, data, out):
    from vllm import SamplingParams
    from transformers import AutoTokenizer
    from onptq_pair import summarize
    path = out / 'selection.jsonl'
    check(sha(path) == old.read_json(out / 'consequence.json')['selection_sha256'], 'selection')
    tokenizer = AutoTokenizer.from_pretrained(root / 'Qwen3-4B', local_files_only=True)
    prompts = {x['problem_id']:x for x in old.read_rows(root / 'input/prompts.jsonl')}
    work = []
    for pair in old.read_rows(path):
        if pair['high'] is None:
            continue
        pid = pair['problem_id']
        for band in ('high', 'low'):
            f = pair[band]
            for branch in ('R', 'C'):
                pre = data[pid]['tokens'][:f['pos']] + [f[branch]] + f['short_' + branch]
                check(len(pre) == f['pos'] + 5 and not set(pre).intersection(EOS), 'prefix')
                work.append((dict(problem_id=pid, band=band, branch=branch, **f), pre))
    rows, seconds, generated = [], 0., 0
    for start in range(0, len(work), 32):
        batch = work[start:start+32]
        reqs = [dict(prompt_token_ids=prompts[m['problem_id']]['prompt_token_ids'] + pre)
                for m, pre in batch]
        params = [SamplingParams(temperature=0., seed=SEED, stop_token_ids=EOS,
                                 max_tokens=LIMIT - len(pre), detokenize=False) for _, pre in batch]
        t = time.monotonic()
        answers = engine.generate(reqs, sampling_params=params, use_tqdm=True)
        seconds += time.monotonic() - t
        for (meta, pre), req, item in zip(batch, reqs, answers, strict=True):
            check(item.finished and item.prompt_token_ids == req['prompt_token_ids'], 'prefill')
            gen = item.outputs[0]
            ids = pre + list(gen.token_ids)
            generated += len(gen.token_ids)
            check(len(pre) < len(ids) <= LIMIT and (gen.finish_reason == 'stop' or
                  (gen.finish_reason == 'length' and len(ids) == LIMIT)), 'stop')
            completion = SimpleNamespace(token_ids=ids, stop_reason=gen.stop_reason,
                finish_reason=gen.finish_reason, text=tokenizer.decode(
                    ids, skip_special_tokens=False, clean_up_tokenization_spaces=False))
            diag = old.diagnose(prompts[meta['problem_id']], completion, tokenizer, 151667, 151668)
            rows.append({**meta, **diag})
        old.write_rows(out / 'branches.jsonl', rows)
        print('completed', len(rows), '/', len(work), seconds, flush=True)
    metrics = summarize(rows) if rows else dict(n=0)
    metrics.update(coverage_total=64, seed=SEED, long_seconds=seconds, long_new_tokens=generated)
    old.write_json(out / 'metrics.json', metrics)
    return dict(long_seconds=seconds, long_new_tokens=generated, rows=len(rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stage', choices=STAGES)
    args = parser.parse_args()
    root, out, stage = args.root.resolve(), args.out.resolve(), args.stage
    start = time.monotonic()
    data = inputs(root)
    cache = out / 'cache'
    if not stage:
        out.mkdir(exist_ok=False)
        cache.mkdir()
        weights(root)
        old.write_json(out / 'config.json', dict(input_sha256=HASHES, seed=SEED,
            max_generated=LIMIT, steps=4, candidates=16, scan=256, temperature=0.))
        for name in STAGES:
            subprocess.run([sys.executable, __file__, '--root', str(root), '--out', str(out),
                            '--stage', name], check=True)
        weights(root)
        cache.rmdir()
        old.write_json(out / 'done.json', dict(seconds=time.monotonic() - start,
            hashes={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()}))
        return
    from vllm import LLM
    quant = stage in ('fork', 'solve')
    model = root / ('w3a16_gptq_cot' if quant else 'Qwen3-4B')
    engine = LLM(model=str(model), tokenizer=str(root / 'Qwen3-4B'), max_model_len=18432,
        gpu_memory_utilization=.90, dtype='bfloat16', kv_cache_dtype='auto', enforce_eager=False,
        max_num_seqs=32, enable_prefix_caching=False, generation_config='vllm', seed=SEED,
        worker_extension_cls='m1_w4_replay.W4Capture', quantization='humming' if quant else None)
    runtime, = engine.collective_rpc('m1_inspect')
    runtime['backend'] = engine.model_config.quantization
    check(not quant or (runtime['backend'] == 'humming' and
          runtime['methods'].get('HummingLinearMethod') == 144), runtime)
    ready = time.monotonic()
    info = solve(engine, root, data, out) if stage == 'solve' else first_stages(
        stage, engine, data, cache, out)
    old.write_json(out / (stage + '.json'), dict(runtime=runtime, init_s=ready - start,
                   work_s=time.monotonic() - ready, **info))


if __name__ == '__main__':
    main()
