"""Generate recall by exposure and a measured Figure 1 from a completed pair."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

def main(out):
    with (out/'protocol.json').open() as f: protocol=json.load(f)
    bins=protocol['bins']
    samples=protocol['persons_per_bin']
    metrics={}
    aggregate=[]
    modes=('bf16','nvfp4')
    colors=('#C44E68','#287FA5')
    fig,(ax,loss_ax)=plt.subplots(1,2,figsize=(8.8,3.6),width_ratios=[2.1,1],layout='constrained')
    for mode,color in zip(modes,colors):
        run=json.loads((out/f'{mode}.json').read_text())
        with (out/f'{mode}-facts.csv').open() as f: rows=list(csv.DictReader(f))
        assert len(rows)==3*len(bins)*samples
        assert len({(r['person'],r['stage']) for r in rows})==len(rows)
        recall=[]
        for stage in ('before','immediate','delayed'):
            for count in bins:
                sub=[r for r in rows if r['stage']==stage and int(r['exposures'])==count]
                assert len(sub)==samples
                hits=sum(r['prediction']==r['target'] for r in sub)
                if stage=='delayed':
                    assert all(int(r['step'])-int(r['last_step'])==protocol['delay_updates'] for r in sub)
                    recall.append(hits/samples)
                aggregate.append(dict(mode=mode,stage=stage,exposures=count,facts=samples,hits=hits,recall=hits/samples,
                                      p_correct_mean=np.mean([float(r['p_correct']) for r in sub])))
        low=np.mean([v for b,v in zip(bins,recall) if b in protocol['low_bins']])
        target=protocol['exposure_target_recall']
        crossing=[]
        for left,right,lo,hi in zip(bins,bins[1:],recall,recall[1:]):
            if lo<target<=hi:
                crossing.append(float(left*(right/left)**((target-lo)/(hi-lo))))
        metrics[mode]=dict(initial=run['initial_sha256'],low_delayed_recall=float(low),recall=recall,
                           exposures_to_target=crossing[0] if len(crossing)==1 else None,
                           validation_nll=run['validation_nll'])
        ax.plot(bins,100*np.array(recall),label=mode.upper() if mode=='bf16' else 'Simulated NVFP4',
                color=color,marker='s' if mode=='bf16' else 'o',linestyle='--' if mode=='bf16' else '-')
    assert metrics['bf16']['initial']==metrics['nvfp4']['initial']
    with (out/'recall.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(aggregate[0]))
        writer.writeheader(); writer.writerows(aggregate)
    ax.set_xscale('log',base=2)
    ax.set_xticks(bins,labels=bins)
    ax.set_ylim(0,max(52, max(max(v['recall']) for v in metrics.values())*110))
    ax.axhline(target*100,linewidth=.7,color='gray',linestyle=':')
    ax.set(xlabel='Training exposures per fact',ylabel='Delayed recall (%)',title='After 24 further updates')
    ax.legend(frameon=False)
    nll=[metrics[m]['validation_nll'] for m in modes]
    bars=loss_ax.bar(['BF16','Sim. NVFP4'],nll,color=colors)
    loss_ax.bar_label(bars,fmt='%.3f',padding=3)
    loss_ax.set(ylabel='Mean NLL (nats/token)',title='Held-out background phrasing',ylim=(0,max(nll)*1.18))
    fig.savefig(out/'figure1.png',dpi=180)
    metrics['relative_nll_gap']=nll[1]/nll[0]-1
    metrics['nll_within_protocol_tolerance']=abs(metrics['relative_nll_gap'])<=protocol['mean_loss_close_relative']
    (out/'summary.json').write_text(json.dumps(metrics,indent=2)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    main(parser.parse_args().directory)
