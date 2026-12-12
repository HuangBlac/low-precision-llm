from pathlib import Path
import json,time,shutil
import requests,torch
from coordinator_drive import durable_latest,lib
from vault import digest,restore
p=Path(__file__).resolve().parent
receipt=durable_latest()
dst=p/'corpus'/'local-recovery';dst.mkdir(exist_ok=True);part=dst/'archive.tmp';file=dst/'paired.tar'
if not file.is_file():
    for attempt in range(7):
        first=part.stat().st_size if part.exists() else 0
        headers={'Authorization':'Bearer '+lib['access']()['access_token']}
        if first:headers['Range']=f'bytes={first}-'
        try:
            with requests.get('https://www.googleapis.com/drive/v3/files/'+receipt['id'],params={'alt':'media'},headers=headers,stream=True,timeout=(30,120)) as r:
                if r.status_code in (403,429,500,502,503,504):raise OSError(f'Drive {r.status_code}')
                r.raise_for_status()
                if first and r.status_code==206:assert r.headers['Content-Range'].startswith(f'bytes {first}-')
                with part.open('ab' if r.status_code==206 and first else 'wb') as f:
                    for b in r.iter_content(2*1024*1024):f.write(b)
            assert part.stat().st_size==receipt['size'] and digest(part,'md5')==receipt['md5']
            part.replace(file);break
        except (OSError,requests.RequestException) as ex:
            print(type(ex).__name__,flush=True);time.sleep(min(60,2**(attempt+1)))
    else:raise RuntimeError('Drive read did not finish')
for f in ['config.json','model.py','mixed-manifest.json']:shutil.copy(p/f,dst/f)
if not (dst/'restored.json').is_file():restore(dst,file,receipt)
result={}
for mode in ('bf16','nvfp4'):
    state=torch.load(dst/'ckpt'/(mode+'.pt'),mmap=True,map_location='cpu',weights_only=False)
    assert state['step']==16 and all(float(q['step'])==16 for q in state['opt']['state'].values())
    result[mode]=dict(step=state['step'],adam_states=len(state['opt']['state']),model_entries=len(state['model']))
result['bytes']=file.stat().st_size
result['archive_sha256_matches_source']=digest(file)==json.loads((p/'persisted-16.json').read_text())['sha256']
assert result['archive_sha256_matches_source']
(p/'local-copy-check.json').write_text(json.dumps(result,indent=2));print(result)
