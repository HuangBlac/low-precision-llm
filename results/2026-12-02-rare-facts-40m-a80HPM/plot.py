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
    b.plot(json.loads((p/'config.json').read_text())['gate_steps'],s[m]['gate_nll'],color=color,marker=marker,linestyle=style)
a.set_xscale('log',base=2);a.set_xticks(bins,labels=bins)
a.set_ylim(-2,102);a.axhline(50,color='gray',linewidth=.7,linestyle=':')
a.set(xlabel='Exposures per fact',ylabel='Delayed top-1 recall (%)',title='Main fact set (128 per bin)')
a.legend(frameon=False)
b.set(xlabel='Training update',ylabel='NLL (nats/token)',title='Held-out FineWeb-Edu')
b.set_xticks(json.loads((p/'config.json').read_text())['gate_steps'])
fig.savefig(p/'figure1.png',dpi=175)
# Publish the report only after the complete summary and figure exist.
if __name__ == '__main__':
    import subprocess, sys
    subprocess.run([sys.executable, str(Path(__file__).with_name('report.py'))], check=True)
