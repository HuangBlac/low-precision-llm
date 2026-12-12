import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
p=Path(__file__).resolve().parent;s=json.loads((p/'summary.json').read_text())
fig,(a,b)=plt.subplots(1,2,figsize=(9.4,3.8),width_ratios=(1.5,1),layout='constrained')
bins=[2**i for i in range(9)]
for m,c,marker,line in [('bf16','#C44E68','s','--'),('nvfp4','#287FA5','o','-')]:
    a.plot(bins,[100*v for v in s[m]['recall']],color=c,marker=marker,linestyle=line,label='BF16' if m=='bf16' else 'Simulated NVFP4')
    val=[json.loads(v) for v in (p/'output'/m/'validation.jsonl').read_text().splitlines() if json.loads(v)['readout']=='bf16']
    b.plot([v['step'] for v in val],[v['nll'] for v in val],color=c,marker=marker,linestyle=line)
a.set_xscale('log',base=2);a.set_xticks(bins,labels=bins);a.set_ylim(0,100)
a.set(xlabel='Exposures per person',ylabel='Final fact recall (%)',title='200 persons per bin, six attributes')
a.legend(frameon=False)
b.set(xlabel='Training step',ylabel='NLL (nats/token)',title='2,000 fresh biographies')
fig.savefig(p/'figure1.png',dpi=180)
