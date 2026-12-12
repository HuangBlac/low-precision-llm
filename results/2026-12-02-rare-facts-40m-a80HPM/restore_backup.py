"""Re-stage the last verified paired checkpoint onto an empty replacement VM."""
from pathlib import Path
import tarfile,json,hashlib,sys,subprocess as sp
from concurrent.futures import ThreadPoolExecutor
p=Path(__file__).resolve().parent
name=sys.argv[1];assert name in {'facts40m-l4','facts40m-a100','facts40m-g4'}
root=p/'corpus'/'restart'
saved=max((d for d in root.iterdir() if (d/'complete').exists()),key=lambda d:int(d.name))
info=json.loads((saved/'ready.json').read_text())
cli=str(Path.home()/'.local/bin/colab');key=str(Path.home()/'.config/colab-cli/ssh/colab_ed25519')
def cmd(s):sp.run([cli,'ssh','-s',name,'-i',key,'--',s],check=True)
cmd('cd /content/facts40 && test ! -e output && test ! -e ckpt && mkdir -p recovery')
def send(n):
    assert hashlib.sha256((saved/n).read_bytes()).hexdigest()==info[n]
    sp.run([cli,'upload','-s',name,str(saved/n),'/content/facts40/recovery/'+n],check=True)
with ThreadPoolExecutor(4) as pool:list(pool.map(send,info))
cmd('cd /content/facts40 && mkdir ckpt && cd recovery && cat part-* | tar xf - && mv bf16.pt nvfp4.pt ../ckpt/ && cd .. && tar xzf recovery/small.tgz && test -f output/bf16/'+f'{int(saved.name):05d}'+'/done')
print('restored verified segment',saved.name,flush=True)
