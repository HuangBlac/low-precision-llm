"""One-use Drive upload tickets + immutable, hash-checked paired checkpoints."""
import hashlib,json,os,tarfile,time
from pathlib import Path
import requests
def digest(p,alg='sha256'):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,alg).hexdigest()
def post_pair(root,step,ticket):
    root=Path(root)
    import torch
    records={}
    for mode in ('bf16','nvfp4'):
        assert (root/f'output/{mode}/{step:05d}/done').read_text()==str(step)
        statefile=root/f'ckpt/{mode}.pt'
        header=torch.load(statefile,map_location='cpu',mmap=True,weights_only=False)
        assert header['step']==step
        del header
        records[mode]=digest(statefile)
    meta=dict(step=step,files=records,config=digest(root/'config.json'),model=digest(root/'model.py'),inputs=digest(root/'mixed-manifest.json'))
    (root/'checkpoint.json').write_text(json.dumps(meta))
    pack=root/'paired.tar'
    with tarfile.open(pack,'w') as a:
        for item in ['ckpt/bf16.pt','ckpt/nvfp4.pt','output','checkpoint.json']+(['reference.json'] if (root/'reference.json').is_file() else []):
            a.add(root/item,arcname=item)
    url=Path(ticket).read_text().strip()
    size=pack.stat().st_size; pos=0
    with pack.open('rb') as f:
        failures=0
        while pos<size:
            f.seek(pos);chunk=f.read(256*1024*1024)
            try:
                r=requests.put(url,data=chunk,headers={'Content-Range':f'bytes {pos}-{pos+len(chunk)-1}/{size}'},timeout=100)
                if r.status_code==308:
                    new=int(r.headers['Range'].split('-')[-1])+1
                    if new<=pos:raise RuntimeError('No upload progress')
                    pos=new;failures=0;continue
                if r.status_code in (200,201):break
                limited = r.status_code==403 and 'rateLimitExceeded' in r.text
                if not limited and r.status_code not in (429,500,502,503,504):raise RuntimeError(f'checkpoint upload HTTP {r.status_code}')
            except requests.RequestException:pass
            failures+=1
            print('Drive upload backoff', failures, pos, flush=True)
            if failures>9:raise RuntimeError('Checkpoint upload unavailable')
            time.sleep(min(2**failures,90))
            try:q=requests.put(url,headers={'Content-Range':f'bytes */{size}','Content-Length':'0'},timeout=45)
            except requests.RequestException:continue
            if q.status_code in (200,201):r=q;break
            if q.status_code==308:pos=int(q.headers.get('Range','0--1').split('-')[-1])+1 if 'Range' in q.headers else 0
    obj=r.json()
    assert int(obj['size'])==size and obj['md5Checksum']==digest(pack,'md5')
    receipt=dict(id=obj['id'],step=step,size=size,sha256=digest(pack),md5=obj['md5Checksum'],state=meta)
    (root/f'persisted-{step}.json').write_text(json.dumps(receipt,indent=2))
    print('Durable checkpoint verified:',step,size,flush=True)
def restore(root,pack,receipt):
    root=Path(root)
    assert not (root/'ckpt').exists() and not (root/'output').exists()
    assert Path(pack).stat().st_size==receipt['size'] and digest(pack,'md5')==receipt['md5']
    if 'sha256' in receipt:assert digest(pack)==receipt['sha256']
    with tarfile.open(pack) as a:a.extractall(root,filter='data')
    meta=json.loads((root/'checkpoint.json').read_text())
    assert meta['step']==receipt['step']
    if 'state' in receipt:assert meta==receipt['state']
    for f,k in [('config.json','config'),('model.py','model'),('mixed-manifest.json','inputs')]:assert digest(root/f)==meta[k]
    for m,sha in meta['files'].items():assert digest(root/f'ckpt/{m}.pt')==sha
    (root/'restored.json').write_text(json.dumps(receipt))
