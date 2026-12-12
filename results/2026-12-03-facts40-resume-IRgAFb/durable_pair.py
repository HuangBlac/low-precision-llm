"""Full-data entry point for a separately authorized run with pre-issued Drive tickets.

After a replacement VM downloads the newest committed pair into this directory,
finished segments are skipped. Training may pause at any complete segment.
This entry point is not called by the short acceptance test.
"""
import argparse,json
from pathlib import Path
def run(until,tickets):
    import train_pair as t
    from vault import post_pair
    if t.short:raise ValueError('full-data entry requires the frozen training stream')
    if not 0<until<=t.steps:raise ValueError('invalid stopping point')
    root=t.p
    ends=sorted(set([16,64,*range(512,t.steps,512),t.steps]))
    if until not in ends:raise ValueError('choose an existing segment end')
    prior=0
    markers=list(root.glob('persisted-*.json'))
    if (root/'restored.json').is_file():markers.append(root/'restored.json')
    if markers:
        prior=max(json.loads(f.read_text())['step'] for f in markers)
        assert all((t.out/m/f'{prior:05d}'/'done').is_file() for m in ['bf16','nvfp4'])
    for step in ends:
        if step<=prior:continue
        if step>until:break
        ticket=tickets/f'ticket-{step}'
        # No spending past a boundary for which a durable write cannot be made.
        if not ticket.is_file():raise FileNotFoundError(f'missing upload capability for step {step}')
        for mode in ['bf16','nvfp4']:
            if not (t.out/mode/f'{step:05d}'/'done').exists():t.segment(mode,step)
        post_pair(root,step,ticket)
        # post_pair publishes the receipt only after remote length and checksum match.
        assert (root/f'persisted-{step}.json').is_file()
    if until==t.steps:(t.out/'complete').write_text(str(t.steps))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--until',required=True,type=int)
    ap.add_argument('--tickets',required=True,type=Path)
    args=ap.parse_args();run(args.until,args.tickets)
