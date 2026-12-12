"""Descriptive timing split, secondary to the preregistered all-person gate."""
from pathlib import Path
import json,csv
p=Path(__file__).resolve().parent
for d in [p.parent/'2026-12-03-synthetic-40m-HCNXih',p]:
    if not (d/'output/nvfp4/done.json').is_file():continue
    total=json.loads((d/'data.json').read_text())['steps']
    results=[]
    for mode in ('bf16','nvfp4'):
        groups={}
        with (d/'output'/mode/'cal.csv').open() as f:
            for r in csv.DictReader(f):
                key=int(r['person']),int(r['a']),int(r['k'])
                groups.setdefault(key,{})[int(r['lag'])]=int(r['hit']),int(r['step'])
        for start,end in [(0,.5),(.5,.8),(.8,1)]:
            sub=[v for (_,_,k),v in groups.items() if k<=8 and start<v[0][1]/total<=end]
            if not sub:continue
            results.append(dict(mode=mode,last_exposure_fraction=[start,end],facts=len(sub),
                immediate=sum(v[0][0] for v in sub)/len(sub),delayed=sum(v[16][0] for v in sub)/len(sub),
                gains=sum(v[16][0]>v[0][0] for v in sub)/len(sub),flips=sum(v[16][0]!=v[0][0] for v in sub)/len(sub)))
    (d/'calibration-timing.json').write_text(json.dumps(results,indent=2))
