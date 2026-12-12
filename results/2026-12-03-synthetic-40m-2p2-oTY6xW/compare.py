from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
p=Path(__file__).resolve().parent
dirs=[p.parent/'2026-12-03-synthetic-40m-HCNXih',p]
fig,axes=plt.subplots(1,2,figsize=(9.3,4),sharey=True,layout='constrained')
bins=[2**i for i in range(9)]
for ax,d in zip(axes,dirs):
    s=json.loads((d/'summary.json').read_text())
    for m,c,sty,marker in [('bf16','#C44E68','--','s'),('nvfp4','#287FA5','-','o')]:
        ax.plot(bins,[100*x for x in s[m]['recall']],color=c,linestyle=sty,marker=marker,label='BF16' if m=='bf16' else 'Simulated NVFP4')
    ax.set_xscale('log',base=2);ax.set_xticks(bins,labels=bins);ax.set_ylim(-2,104);ax.axhline(50,color='#a0a0a0',linestyle=':',linewidth=.8)
    ax.set_title(f"{s['train_tokens']/1e6:.1f}M training tokens")
    ax.set_xlabel('Exposures per fact')
axes[0].set_ylabel('Final top-1 recall (%)')
axes[1].legend(frameon=False,loc='lower right')
fig.savefig(p/'both-budgets.png',dpi=180)
