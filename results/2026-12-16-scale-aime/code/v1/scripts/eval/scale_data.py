"""Build disjoint MATH training prompts, sample W3, and select closed integer pairs."""
import argparse
import hashlib
import random
import re
from pathlib import Path
import run_aime_baseline as aime


def prepare(assets, out):
    import pyarrow.parquet as pq
    import pyarrow.json as paj
    import pyarrow as pa
    from transformers import AutoTokenizer
    root = Path(__file__).resolve().parents[2]
    train = assets / 'data/math-lighteval-train.parquet'
    sha = hashlib.sha256(train.read_bytes()).hexdigest()
    if sha != 'eca6e667f4305dd5e5ba09b4fd55e7f3174a0fbe361cdfd4c44758b593a76933':
        raise ValueError('wrong train revision')
    tok = AutoTokenizer.from_pretrained(assets/'Qwen3-4B', local_files_only=True)
    def key(s):
        return ''.join(s.split())
    # Only read question text for the MATH-500 exclusion set.
    opts = paj.ParseOptions(explicit_schema=pa.schema([('problem', pa.string())]),
                            unexpected_field_behavior='ignore')
    excluded = {key(x) for x in paj.read_json(assets/'data/math500.jsonl',
                                              parse_options=opts).column(0).to_pylist()}
    if len(excluded) != 500:
        raise ValueError('exclusion list')
    old = root/'results/2026-12-08-reasoning-quant-overthinking/a100-20261209/full/bf16_cot_calib.jsonl'
    for path in (old, root/'data/aime2425.jsonl'):
        excluded.update(key(r['problem']) for r in aime.read_rows(path))
    n = len(excluded)
    rows = pq.read_table(train).to_pylist()
    order = list(range(len(rows)))
    random.Random(aime.DEFAULT_SEEDS[0]).shuffle(order)
    selected = []
    for i in order:
        r = rows[i]
        answer = aime.last_boxed(r['solution'])
        if (r['level'] != 'Level 5' or key(r['problem']) in excluded or
                not re.fullmatch('[+-]?[0-9]+', answer or '') or r['solution'].count(r'\boxed') != 1):
            continue
        selected.append(dict(problem_id=f'math_train/{i}', problem=r['problem'],
                             year=0, answer=str(int(answer)), source=sha))
        excluded.add(key(r['problem']))
        if len(selected) == 128:
            break
    if len(selected) != 128:
        raise ValueError(len(selected))
    prompts = aime.render_prompts(selected, tok, 16384, 18432)
    out.mkdir(parents=True, exist_ok=False)
    aime.write_rows(out/'prompts.jsonl', prompts)
    aime.write_json(out/'selection.json', dict(excluded=n, train_sha256=sha, count=len(prompts),
                    seed=aime.DEFAULT_SEEDS[0], source_ids=[p['problem_id'] for p in prompts]))


def sample(base, w3, out, draws):
    import os
    os.environ['VLLM_USE_FLASHINFER_SAMPLER'] = '0'
    from transformers import GenerationConfig
    from vllm import LLM, SamplingParams
    from scale_objectives import select_pairs
    prompts = aime.read_rows(out/'prompts.jsonl')
    engine = LLM(model=str(w3), tokenizer=str(base), quantization='humming', dtype='bfloat16',
                 max_model_len=18432, max_num_seqs=32, enable_prefix_caching=False,
                 generation_config='vllm', seed=aime.DEFAULT_SEEDS[0])
    stop = GenerationConfig.from_pretrained(base).eos_token_id
    rows = []
    for seed in aime.DEFAULT_SEEDS[:draws]:
        dest = out/f'draw_{seed}.jsonl'
        if not dest.exists():
            params = SamplingParams(temperature=.6, top_p=.95, top_k=20, max_tokens=16384,
                                    seed=seed, skip_special_tokens=False,
                                    stop_token_ids=stop if isinstance(stop,list) else [stop])
            generated = engine.generate([{'prompt_token_ids':p['prompt_token_ids']} for p in prompts], params)
            draw = []
            for p, g in zip(prompts, generated, strict=True):
                if not g.finished or p['prompt_token_ids'] != g.prompt_token_ids:
                    raise ValueError(p['problem_id'])
                c = g.outputs[0]
                _, closed, final = c.text.partition('</think>')
                box = aime.last_boxed(final)
                if final.count(r'\boxed') != 1 or not re.fullmatch('[+-]?[0-9]+', box or ''):
                    box = None
                good = bool(c.finish_reason=='stop' and closed and box and int(box)==int(p['answer']))
                draw.append(dict(problem_id=p['problem_id'], seed=seed, correct_complete=good,
                                 answer=p['answer'], boxed_answer=box, think_closed=bool(closed),
                                 finish_reason=c.finish_reason, token_ids=list(c.token_ids),
                                 generated_tokens=len(c.token_ids)))
            aime.write_rows(dest,draw)
        draw = aime.read_rows(dest)
        if [(r['problem_id'],r['seed']) for r in draw] != [(p['problem_id'],seed) for p in prompts]:
            raise ValueError(dest)
        rows.extend(draw)
    inputs = {p['problem_id']:p['prompt_token_ids'] for p in prompts}
    pairs = [dict(problem_id=p['problem_id'], prompt=inputs[p['problem_id']], prefix=k,
                  pos=p['token_ids'], neg=n['token_ids'], seeds=[p['seed'],n['seed']])
             for p,n,k in select_pairs(rows)[:64]]
    if not pairs:
        raise ValueError('no complete correct/incorrect pairs')
    aime.write_rows(out/'pairs.jsonl',pairs)
    print('training pairs',len(pairs))


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    ap.add_argument('--assets',type=Path)
    ap.add_argument('--base',type=Path)
    ap.add_argument('--w3',type=Path)
    ap.add_argument('--draws',type=int,choices=(1,2,4),default=2)
    args = ap.parse_args()
    if args.assets:
        prepare(args.assets, args.out)
    else:
        sample(args.base,args.w3,args.out,args.draws)
