"""Run the frozen pair on an already probed, dedicated named session; release it."""
from pathlib import Path
import json,re,sys,subprocess as sp,time,threading,shlex,tarfile
from statistics import median
p=Path(__file__).resolve().parent
cli=str(Path.home()/'.local/bin/colab');key=str(Path.home()/'.config/colab-cli/ssh/colab_ed25519')
name=sys.argv[1]; assert name in ('rarefacts-c4-l4','rarefacts-c4-a100')
baseline=359.18
busy=threading.Lock()
finished=threading.Event()
def tool(*args,timeout=100):
    return sp.check_output([cli,*args],text=True,stderr=sp.STDOUT,timeout=timeout)
def remote(command,timeout=100): return tool('ssh','-s',name,'-i',key,'--',command,timeout=timeout)
def usage():
    txt=tool('usage',timeout=30)
    b=float(re.search(r'Current balance: ([\d.]+)',txt).group(1))
    rate=float(re.search(r'Usage rate: ([\d.]+)',txt).group(1))
    return b,rate
def stop():
    with busy:
        if not finished.is_set():
            for attempt in range(3):
                try:
                    print(tool('stop','-s',name,timeout=60),flush=True);finished.set();break
                except Exception as exc: print(type(exc).__name__,flush=True)
def monitor():
    while not finished.wait(15):
        try:
            b,r=usage()
            if baseline-b>=46 or time.monotonic()>=deadline:
                print('Budget reserve reached; releasing session',flush=True);stop();return
        except Exception:
            if time.monotonic()>=deadline:stop();return
def download():
    remote('cd /content/rarefacts && tar -czf /content/rarefacts-results.tgz output && ls -l /content/rarefacts-results.tgz')
    saved=p/f'{name}-results.tgz'
    tool('download','-s',name,'/content/rarefacts-results.tgz',str(saved),timeout=90)
    root=p/name;root.mkdir(exist_ok=True)
    with tarfile.open(saved) as archive: archive.extractall(root,filter='data')
try:
    b,r=usage()
    for _ in range(3):
        if r>0:break
        time.sleep(4);b,r=usage()
    if r<=0:raise RuntimeError('Cannot verify billing rate')
    budget=46-max(0,baseline-b)
    if budget<=0:raise RuntimeError('CU reserve reached')
    deadline=time.monotonic()+3600*budget/r
    threading.Thread(target=monitor,daemon=True).start()
    print('balance, hourly CU',b,r,flush=True)
    print(tool('upload','-s',name,str(p/'corpus/job.tgz'),'/content/rarefacts-job.tgz',timeout=240),flush=True)
    print(remote('mkdir -p /content/rarefacts && cd /content/rarefacts && tar -xzf /content/rarefacts-job.tgz && python -c "import torch,numpy,triton; print(torch.__version__, torch.cuda.get_device_name(),triton.__version__)"'),flush=True)
    check="import hashlib,pathlib,json; d=json.load(open('inputs.json'))['sha256']; assert all(hashlib.sha256((pathlib.Path('corpus')/n).read_bytes()).hexdigest()==d[n] for n in ('mixed.npy','facts.json','validation.npy'))"
    remote('cd /content/rarefacts && python -c '+shlex.quote(check))
    times=[]
    for m in ('bf16','nvfp4'):
        print(remote('cd /content/rarefacts && python -u train.py '+m+' --bench',timeout=300),flush=True)
        times.append(median(float(x.split(',')[-1]) for x in remote('tail -8 /content/rarefacts/output/'+m+'-bench-steps.csv').splitlines() if re.match(r'^\d+,',x)))
    projected=1.25*2048*sum(times)+180
    print('step seconds, projected seconds',times,projected,flush=True)
    if projected>deadline-time.monotonic():raise RuntimeError('Full pair exceeds authorized CU at measured rate')
    for m in ('bf16','nvfp4'):
        print('starting',m,flush=True)
        remote('cd /content/rarefacts && python -u train.py '+m+' >output/'+m+'.log 2>&1 || { tail -35 /content/rarefacts/output/'+m+'.log; exit 1; }',
               timeout=max(1,int(deadline-time.monotonic())))
        download()
    print('Pair downloaded',flush=True)
except sp.CalledProcessError as e:
    print(e.output,flush=True);raise
finally:
    stop()
    try: print('final usage',usage(),flush=True)
    except Exception:pass
