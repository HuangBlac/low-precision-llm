"""Stage a frozen stream with small retriable uploads, then verify it on the GPU VM."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess as sp,time,sys,gzip,json,hashlib,tarfile,shlex
p=Path(__file__).resolve().parent;data=p/'corpus';name=sys.argv[1]
cli=str(Path.home()/'.local/bin/colab');key=str(Path.home()/'.config/colab-cli/ssh/colab_ed25519')
def tool(*args,timeout=300):return sp.check_output([cli,*args],text=True,stderr=sp.STDOUT,timeout=timeout)
def cmd(s,timeout=300):return tool('ssh','-s',name,'-i',key,'--',s,timeout=timeout)
remote='/content/facts40'
print(cmd(f'mkdir -p {remote}/parts {remote}/corpus'),flush=True)
with tarfile.open(data/'run.tgz','w:gz') as t:
    for n in ['model.py','model_reference.py','train_pair.py','archive_segment.py','config.json','protocol.md','mixed-manifest.json','corpus/facts.json','corpus/validation.u16']:
        t.add(p/n,arcname=n)
tool('upload','-s',name,str(data/'run.tgz'),remote+'/run.tgz')
print(cmd('cd '+remote+' && tar xzf run.tgz'),flush=True)
names=[]
cache=data/'parts';cache.mkdir(exist_ok=True)
with (data/'mixed.u16').open('rb') as f:
    for idx in range(1000):
        b=f.read(24*1024*1024)
        if not b:break
        dest=cache/f'{idx:04d}.gz'
        if not dest.exists():dest.write_bytes(gzip.compress(b,compresslevel=1,mtime=0))
        names.append(dest)
def upload(f):
    for attempt in range(4):
        try:
            tool('upload','-s',name,str(f),remote+'/parts/'+f.name,timeout=300)
            print('uploaded',f.name,flush=True);return
        except (sp.SubprocessError,OSError):
            if attempt==3:raise
            time.sleep(3*(attempt+1))
with ThreadPoolExecutor(4) as pool:list(pool.map(upload,names))
m=json.loads((p/'mixed-manifest.json').read_text())
check="import json,hashlib,pathlib; d=json.load(open('mixed-manifest.json')); p=pathlib.Path('corpus'); assert all(hashlib.file_digest(open(p/n,'rb'),'sha256').hexdigest()==d[k] for n,k in [('mixed.u16','mix_sha256'),('facts.json','probe_sha256'),('validation.u16','val_sha256')])"
print(cmd('cd '+remote+' && gzip -dc parts/*.gz >corpus/mixed.tmp && mv corpus/mixed.tmp corpus/mixed.u16 && python -c '+shlex.quote(check),timeout=300),flush=True)
print('stage and hashes OK',flush=True)
