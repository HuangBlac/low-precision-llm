"""Read-only audit. Supply run directory, root with input/, and BF16 tokenizer."""
from argparse import ArgumentParser
from pathlib import Path
import json
import math
from types import SimpleNamespace

from transformers import AutoTokenizer
from onptq_signal import inputs, check, sha, EOS, LIMIT, SEED, HASHES
from onptq_pair import pick, summarize
from run_vllm_overthinking import diagnose, read_json, read_rows


def audit(root, run, tokenizer):
    data = inputs(root)
    manifest = read_json(run / 'done.json')
    for name, digest in manifest['hashes'].items():
        check(sha(run / name) == digest, name)
    config = read_json(run / 'config.json')
    check(config == dict(input_sha256=HASHES, seed=SEED, max_generated=LIMIT, steps=4,
                         candidates=16, scan=256, temperature=0.), 'config')
    for name in ['teacher', 'fork', 'consequence', 'solve']:
        x = read_json(run / (name + '.json'))
        hm = name in ('fork', 'solve')
        check(x['runtime']['backend'] == ('humming' if hm else None), name)
        check(x['runtime']['methods']['HummingLinearMethod' if hm else 'UnquantizedLinearMethod'] == 144,
              'linear backend')
        if name != 'solve':
            check(x['max_logp_error'] < .001, 'replay')
    check(sha(run / 'selection.jsonl') == read_json(run / 'consequence.json')['selection_sha256'],
          'selection changed')
    selection, coverage = {}, dict(total=0, short_stop=0, mismatches=0, omitted=[])
    for pid, line, scored, pair in zip(data, read_rows(run / 'forks.jsonl'),
                                      read_rows(run / 'candidates.jsonl'),
                                      read_rows(run / 'selection.jsonl'), strict=True):
        check(pid == pair['problem_id'] == line['problem_id'] == scored['problem_id'], 'order')
        check(len(line['items']) == min(16, line['n_eligible']), 'candidate count')
        valid = []
        for f, s in zip(line['items'], scored['items'], strict=True):
            coverage['total'] += 1
            check(all(f[k] == s[k] for k in f) and 0 <= f['pos'] < 256, 'candidate')
            check(f['R'] != f['C'] and max(f['R'], f['C']) < 151643, 'fork')
            check(f['e'] == max(0., f['md'] - f['mq']) and (f['mismatch'] or f['e'] > 0), 'margin')
            check(f['md'] >= 0 and (f['mq'] <= 0 if f['mismatch'] else f['mq'] >= 0), 'sign')
            if 'excluded' in s:
                check(s['excluded'] == 'short_stop' and any(
                    len(f[k]) < 4 or f[k][-1] in EOS for k in ('short_R', 'short_C')), 'stop')
                coverage['short_stop'] += 1
                continue
            check(len(f['short_R']) == len(f['short_C']) == len(s['steps']) == 4, 'horizon')
            check(all(0 <= z <= math.log(2) + 1e-10 for z in s['steps']), 'JS')
            check(math.fsum(s['steps']) / 4 == s['a'], 'average')
            valid.append(s)
        expected = pick(valid)
        check((pair['high'], pair['low']) == (expected or (None, None)), 'pair')
        if expected:
            selection[pid] = pair
            coverage['mismatches'] += int(pair['high']['mismatch'])
        else:
            coverage['omitted'].append(pid)
    rows = read_rows(run / 'branches.jsonl') if selection else []
    check(len(rows) == 4 * len(selection), 'incomplete')
    prompts = {p['problem_id']: p for p in read_rows(root / 'input/prompts.jsonl')}
    stopped, new_tokens = set(selection), 0
    for row in rows:
        pid, b, key = row['problem_id'], row['band'], row['branch']
        f = selection[pid][b]
        check(all(f[k] == row[k] for k in f), 'candidate metadata')
        pre = data[pid]['tokens'][:f['pos']] + [f[key]] + f['short_' + key]
        ids = row['token_ids']
        check(len(pre) < len(ids) <= LIMIT and ids[:len(pre)] == pre, 'branch prefix')
        new_tokens += len(ids) - len(pre)
        check(not set(ids[:-1]).intersection(EOS), 'early eos')
        if row['finish_reason'] == 'length':
            check(len(ids) == LIMIT, 'length')
            stopped.discard(pid)
        else:
            check(row['finish_reason'] == 'stop' and ids[-1] in EOS, 'stop')
        text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        replay = diagnose(prompts[pid], SimpleNamespace(token_ids=ids, text=text,
                          stop_reason=row['stop_reason'], finish_reason=row['finish_reason']),
                          tokenizer, 151667, 151668)
        check(all(replay[k] == row[k] for k in replay), ('regrade', pid, b, key))
    metrics = read_json(run / 'metrics.json')
    rec = summarize(rows) if rows else dict(n=0)
    check(all(metrics[k] == v for k, v in rec.items()) and metrics['long_new_tokens'] == new_tokens
          and metrics['seed'] == SEED and metrics['coverage_total'] == 64, 'summary')
    for band in ('high', 'low'):
        if not rows:
            break
        by_id = {pid: [r for r in rows if r['problem_id'] == pid and r['band'] == band]
                 for pid in selection}
        discord = [rs for rs in by_id.values() if sum(r['correct_complete'] for r in rs) == 1]
        coverage[band + '_flips_with_length'] = sum(
            any(r['finish_reason'] == 'length' for r in rs) for rs in discord)
        coverage[band + '_flips_four_stopped'] = sum(rs[0]['problem_id'] in stopped for rs in discord)
    return dict(coverage, selected=len(selection), rows=len(rows), four_stopped=len(stopped),
                new_tokens=new_tokens, hashes=len(manifest['hashes']))


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('run', type=Path)
    p.add_argument('tokenizer', type=Path)
    args = p.parse_args()
    print(json.dumps(audit(args.root, args.run, AutoTokenizer.from_pretrained(
        args.tokenizer, local_files_only=True)), indent=2, ensure_ascii=False))
