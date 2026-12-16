"""Create the per-question view on stdout without touching the archived predictions."""
import csv
import json
from pathlib import Path
import sys

with (Path(__file__).parent / 'run01/branches.jsonl').open() as stream:
    data = {}
    for line in stream:
        r = json.loads(line)
        group = data.setdefault(r['problem_id'], {})
        key = (r['band'], r['branch'])
        if key in group:
            raise ValueError('duplicate')
        group[key] = r


def outcome(r):
    if r['correct_complete']:
        return 'correct'
    if r['unclosed_truncation']:
        return 'unclosed'
    return 'post_close' if r['post_think_truncation'] else 'failed_stop'


writer = None
for pid, rows in data.items():
    view = dict(problem_id=pid, mismatch=int(rows['high', 'R']['mismatch']))
    for band in ('high', 'low'):
        ref, alt = rows[band, 'R'], rows[band, 'C']
        view.update({band + '_' + k: ref[k] for k in ('pos','a','kl','e','js','mq','md','R','C')})
        for b, result in [('R',ref), ('C',alt)]:
            view[band + '_' + b + '_outcome'] = outcome(result)
            view[band + '_' + b + '_tokens'] = result['generated_tokens']
        view[band + '_flip'] = int(ref['correct_complete'] != alt['correct_complete'])
    if writer is None:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(view), lineterminator='\n')
        writer.writeheader()
    writer.writerow(view)
