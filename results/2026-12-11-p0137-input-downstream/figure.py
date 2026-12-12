from pathlib import Path
import json
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parent
data=json.loads((out/'metrics.json').read_text())
cuts=data['cut_effects']
fig,ax=plt.subplots(figsize=(8.6,3.9),layout='constrained')
ax.axhline(0,color='#858585',lw=1)
for k,label,color,mark,style in [('BQ','BF16 upstream, W3 downstream','#287FA5','o','-'),('QB','W3 upstream, BF16 downstream','#C44E68','s','--')]:
    ax.plot([r['cut'] for r in cuts],[r[k] for r in cuts],label=label,color=color,marker=mark,linestyle=style,markersize=3.5,lw=1.7)
ax.set(xlabel='Number of transformer layers before the swap',ylabel='Restoration effect on logit(1) − logit(0)',xlim=(-0.5,36.5))
ax.set_xticks([0,4,8,12,16,20,24,28,32,36])
ax.spines[['top','right']].set_visible(False)
ax.legend(loc='best',frameon=False,fontsize=9)
fig.savefig(out/'residual-crossover.png',dpi=160)
