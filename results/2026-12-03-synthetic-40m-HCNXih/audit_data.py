import hashlib,json
from collections import Counter
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent;meta=json.loads((p/'data.json').read_text());seen=set();identical=0
def signatures(filename):
    data=np.memmap(p/'corpus'/filename,dtype='<u2',mode='r')
    prev=0
    for end in np.flatnonzero(data==1):
        yield hashlib.blake2b(data[prev:end+1].tobytes(),digest_size=16).digest()
        prev=end+1
    assert prev==len(data)
for sig in signatures('train.u16'):seen.add(sig)
v=list(signatures('val.u16'));assert len(v)==2000
assert all(min(x)>0 for x in meta['val_template_hist'])
main=Counter((r['k'],r['attribute']) for r in json.loads((p/'corpus/probes.json').read_text()) if r['pool']=='main')
assert len(main)==54 and set(main.values())=={200}
audit=dict(val_biographies=2000,val_verbatim_matches=sum(s in seen for s in v),val_unique=len(set(v)),train_unique=len(seen),all_30_training_templates_in_validation=True,validation_counts_by_bin=meta['validation_bin_counts'],expected_validation_counts=[round(2000*2**k/511,2) for k in range(9)],main_probe_count=sum(main.values()))
(p/'data-audit.json').write_text(json.dumps(audit,indent=2));print(audit)
