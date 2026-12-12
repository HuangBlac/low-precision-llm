"""Build a document-disjoint paired year-condition probe from genuine FinQA tables."""
import hashlib
import json
import random
import re
import sys
from collections import Counter
from decimal import Decimal
from itertools import combinations
from pathlib import Path

SEED = 174438191
rng = random.Random(SEED)
root = Path(__file__).resolve().parent

def parse_value(cell):
    clean = cell.replace('$', '').replace(',', '').replace(' ', '').strip()
    if re.fullmatch(r'\(\d+(?:\.\d+)?\)', clean):
        clean = '-' + clean[1:-1]
    if not re.fullmatch(r'-?\d+(?:\.\d+)?', clean):
        raise ValueError
    return Decimal(clean)

def make_pair(table, source):
    header = table[0]
    years = sorted((int(cell.strip()), i) for i, cell in enumerate(header[1:], 1)
                   if re.fullmatch(r'(?:19|20)\d\d', cell.strip()))
    if len(years) < 3 or len(set(y for y, _ in years)) != len(years):
        return
    years = years[-3:]
    lines = []
    for row in table[1:]:
        name = ' '.join(row[0].split()).strip(' :') if row else ''
        if not name or len(name) > 60 or not re.search('[a-zA-Z]', name):
            continue
        try:
            vals = [parse_value(row[j]) for _, j in years]
        except (ValueError, IndexError):
            continue
        lines.append((name, vals))
    if len(lines) < 2:
        return
    candidates = list(combinations(lines, 2))
    rng.shuffle(candidates)
    for pair in candidates:
        if pair[0][0].lower() == pair[1][0].lower():
            continue
        results = [v[e] - v[0] for _, v in pair for e in (1, 2)]
        if len(set(results)) == 4:
            break
    else:
        return
    pair = list(pair)
    rng.shuffle(pair)
    target = rng.randrange(2)
    order = [(i,j) for i in (0,1) for j in (1,2)]
    rng.shuffle(order)
    y = [x for x, _ in years]
    col = [0,1,2]
    if rng.randrange(2):
        col.reverse()
    prefix = ['Year | '+' | '.join(str(y[j]) for j in col)]
    for name, v in pair:
        prefix.append(name+' | '+' | '.join(str(v[j]) for j in col))
    opts = []
    for a,(i,j) in enumerate(order):
        v = pair[i][1]
        opts.append(f'{chr(65+a)}. ({v[j]}) - ({v[0]})')
    opts = '\n'.join(opts)
    prompts = {}
    gold = {}
    for group, j in [('usual',2),('variant',1)]:
        question = f'What was the change in {pair[target][0]} from {y[0]} to {y[j]}? Choose the calculation.'
        prompts[group] = '\n'.join([*prefix, question, opts, 'Answer:'])
        gold[group] = order.index((target,j))
    options = [[str(pair[i][1][j]),str(pair[i][1][0])] for i,j in order]
    return dict(page=source,report=source.rsplit('/',1)[0],prompts=prompts,
                gold=gold,options=options,option_semantics=order,target_row=target,
                gold_answers={k:str(Decimal(options[j][0])-Decimal(options[j][1])) for k,j in gold.items()})

raw = Path(sys.argv[1]).read_bytes()
pages = set()
tables = set()
pairs = []
for item in json.loads(raw):
    source = item['id'].rsplit('-',1)[0]
    table = item['table']
    key = json.dumps(table, sort_keys=True)
    if source in pages or key in tables:
        continue
    pages.add(source)
    tables.add(key)
    pair = make_pair(table,source)
    if pair:
        pairs.append(pair)
reports = sorted({p['report'] for p in pairs})
rng.shuffle(reports)
a,b = int(len(reports)*0.60),int(len(reports)*0.75)
split_by_report={r:('train' if i<a else 'dev' if i<b else 'test') for i,r in enumerate(reports)}
for p in pairs:
    p['split']=split_by_report[p['report']]
(root/'cases.jsonl').write_text(''.join(json.dumps(p,ensure_ascii=False)+'\n' for p in pairs))
audit=dict(seed=SEED, source='https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/train.json',
           source_sha256=hashlib.sha256(raw).hexdigest(), cases_sha256=hashlib.sha256((root/'cases.jsonl').read_bytes()).hexdigest(),
           pages=Counter(p['split'] for p in pairs),report_count=Counter(split_by_report.values()))
(root/'data-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
print(audit)
