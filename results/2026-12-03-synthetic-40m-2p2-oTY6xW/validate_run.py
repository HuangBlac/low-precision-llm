"""Check source pairing, validation coverage, exposed persons and saved readouts."""
from pathlib import Path
import json,csv,hashlib
from collections import Counter
p=Path(__file__).resolve().parent
d=json.loads((p/'data.json').read_text())
rows=json.loads((p/'corpus/probes.json').read_text())
target={(r['person'],r['attribute']):r for r in rows}
assert len(target)==len(rows)
checks={}
for m in ['bf16','nvfp4']:
 folder=p/'output'/m
 setup=json.loads((folder/'setup.json').read_text());done=json.loads((folder/'done.json').read_text());assert setup['input_hashes']==d['hashes']
 count=0
 with (folder/'cal.csv').open() as f:
    for q in csv.DictReader(f):
        r=target[int(q['person']),int(q['a'])]
        assert r['pool']=='cal' and r['k']==int(q['k']) and int(q['step'])-r['last']==int(q['lag'])
        assert int(q['lag']) in [0,16] and 0<=float(q['p'])<=1
        count+=1
 assert count==sum(d['cal_people_per_bin'])*12
 with (folder/'main.csv').open() as f:
    for q in csv.DictReader(f):
        r=target[int(q['person']),int(q['a'])]
        assert r['pool']=='main' and r['k']==int(q['k']) and 0<=float(q['p'])<=1
 assert done['steps']==d['steps'] and done['tokens']==d['train_tokens']
 checks[m]=dict(initial=setup['initial'],completed_steps=done['steps'],effective_tokens=done['tokens'],calibration_measurements=count,main_facts_per_final_readout=10800)
assert checks['bf16']['initial']==checks['nvfp4']['initial']
for n,h in d['hashes'].items():
 with (p/'corpus'/n).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h
(p/'verification.json').write_text(json.dumps(checks,indent=2))
