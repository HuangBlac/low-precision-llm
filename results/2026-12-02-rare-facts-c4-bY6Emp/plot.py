"""Plot recorded natural-text losses and held-out low-frequency fact recall."""
from pathlib import Path
import json,sys
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
p=Path(sys.argv[1])
s=json.loads((p/'summary.json').read_text())
fig,(a,b)=plt.subplots(1,2,figsize=(9.1,3.75),layout='constrained')
for m,color,marker,style in [('bf16','#C44E68','s','--'),('nvfp4','#287FA5','o','-')]:
    label='BF16' if m=='bf16' else 'Simulated NVFP4'
    bins=[2**i for i in range(9)]
    a.plot(bins,[r*100 for r in s[m]['recall']],color=color,marker=marker,linestyle=style,label=label)
    b.plot([1792,1920,2048],s['validation_nll'][m],color=color,marker=marker,linestyle=style)
a.set_xscale('log',base=2);a.set_xticks(bins,labels=bins)
a.set_ylim(-2,102);a.axhline(50,color='gray',linewidth=.7,linestyle=':')
a.set(xlabel='Exposures per fact',ylabel='Delayed top-1 recall (%)',title='Main fact set (128 per bin)')
a.legend(frameon=False)
b.set(xlabel='Training update',ylabel='NLL (nats/token)',title='Held-out C4 documents')
b.set_xticks([1792,1920,2048])
fig.savefig(p/'figure1.png',dpi=175)
