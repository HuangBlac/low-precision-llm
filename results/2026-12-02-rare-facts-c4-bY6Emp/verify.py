"""Validate paired provenance, actual schedules and archived target identities."""
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
p=Path(sys.argv[1]); out=Path(sys.argv[2])
facts=json.loads((p/'corpus/facts.json').read_text())
expected=json.loads((p/'inputs.json').read_text())['sha256']
for name,hashvalue in expected.items():
    assert hashlib.sha256((p/'corpus'/name).read_bytes()).hexdigest()==hashvalue
result={}
for mode in ['bf16','nvfp4']:
    with (out/f'{mode}-steps.csv').open() as f:
        steps=list(csv.DictReader(f))
    assert [int(r['step']) for r in steps]==list(range(1,2049))
    losses=np.array([float(r['loss']) for r in steps]); assert np.isfinite(losses).all()
    with (out/f'{mode}-facts.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==2*len(facts) and len({(r['id'],r['stage']) for r in rows})==len(rows)
    for r in rows:
        fact=facts[int(r['id'])]
        assert r['stage'] in ['immediate','delay']
        assert r['pool']==fact['pool'] and int(r['k'])==fact['exposures'] and int(r['target'])==fact['target']
        assert int(r['step'])==fact['last']+(32 if r['stage']=='delay' else 0)
        assert 0<=float(r['probability'])<=1
    result[mode]=dict(steps=len(steps),facts=len(facts),fact_readouts=len(rows),final64_train_nll=losses[-64:].mean(),
                      effective_tokens=2048*16384,step_seconds_median=np.median([float(r['seconds']) for r in steps[12:]]))
print(json.dumps(result,indent=2))
