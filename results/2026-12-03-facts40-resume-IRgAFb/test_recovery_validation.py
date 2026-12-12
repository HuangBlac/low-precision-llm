"""Fault tests for recovery metadata and archive content before opening any GPU."""
import json,tarfile,tempfile,hashlib
from pathlib import Path
from vault import digest,restore
def main():
 with tempfile.TemporaryDirectory() as d:
    root=Path(d);src=root/'example';src.mkdir()
    (src/'ckpt').mkdir();(src/'output').mkdir()
    for f in ['config.json','model.py','mixed-manifest.json']:(src/f).write_text(f)
    states={}
    for mode in ('bf16','nvfp4'):
        file=src/'ckpt'/(mode+'.pt'); file.write_bytes(mode.encode())
        states[mode]=digest(file)
    meta=dict(step=16,files=states,config=digest(src/'config.json'),model=digest(src/'model.py'),inputs=digest(src/'mixed-manifest.json'))
    (src/'checkpoint.json').write_text(json.dumps(meta))
    archive=root/'paired.tar'
    with tarfile.open(archive,'w') as f:
        for key in ['ckpt','output','checkpoint.json']:f.add(src/key,arcname=key)
    receipt=dict(step=16,md5=digest(archive,'md5'),size=archive.stat().st_size)
    dst=root/'replacement';dst.mkdir()
    for name in ['config.json','model.py','mixed-manifest.json']:(dst/name).write_bytes((src/name).read_bytes())
    for bad in [dict(receipt,md5='bad'),dict(receipt,size=12)]:
        try:restore(dst,archive,bad)
        except AssertionError:pass
        else:raise AssertionError('bad archive accepted')
        assert not (dst/'ckpt').exists()
    restore(dst,archive,receipt);assert (dst/'restored.json').exists()
    assert digest(dst/'ckpt/bf16.pt')==states['bf16']
    print('OK: corrupted length/digest rejected, clean fixture restored.')
if __name__=='__main__':main()
