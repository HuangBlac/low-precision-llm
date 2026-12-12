"""Choose the largest preregistered length using timing, never quality metrics."""
import json,sys,re
from statistics import median
from pathlib import Path
p=Path(__file__).resolve().parent
card=sys.argv[1]
rows=[json.loads(x) for x in (p/('fast-'+card+'.log')).read_text().splitlines() if x.startswith('{"steps":')]
if not rows:
 rows=[json.loads(x) for x in (p/('bench-'+card+'.log')).read_text().splitlines() if x.startswith('{"steps":')]
assert len(rows)==1
r=rows[0]
bill=(p/f'billing-start-{card}.txt').read_text()
rate=float(re.search(r'Usage rate: ([\d.]+)',bill)[1])
assert rate>0
balance=float(re.search(r'Current balance: ([\d.]+)',bill)[1])
seconds=sum(median(series[2:]) for series in r['steps'].values())
options=[]
for n in [30517,22888,15259,7629,4096]:
    # Fixed room for queue warm-up and staging, 20% for evaluations, checkpointing and network.
    estimate=rate*(.6+1.2*n*seconds/3600)
    options.append(dict(steps=n,tokens=n*32768,estimated_CU=estimate))
usable=balance-(359.18-50)-1.0
viable=[op for op in options if op['estimated_CU']<usable]
print(json.dumps(dict(gpu=r['gpu'],parameters=r['parameters'],rate=rate,step_seconds=seconds,available=usable,options=options),indent=2))
if not viable:raise SystemExit('No paired duration fits this card')
n=viable[0]['steps'];g=[round(n*.875),round(n*.9375),n]
cfg=dict(steps=n,val_tokens=524288,validation_steps=sorted(set([*range(1000,n,1000),*g])),gate_steps=g)
(p/'selected-config.json').write_text(json.dumps(cfg,indent=2))
