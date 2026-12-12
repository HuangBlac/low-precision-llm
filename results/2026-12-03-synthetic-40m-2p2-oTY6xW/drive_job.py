"""Stage the short job, supervise independently over the contents API and release."""
from pathlib import Path
import subprocess as sp,time,json,tarfile,re,sys
p=Path(__file__).resolve().parent
cli=Path.home()/'.local/bin/colab';key=Path.home()/'.config/colab-cli/ssh/colab_ed25519'
name='synthetic-bio-2p2-l4';remote='/content/synthetic-bio'
def tool(*a,timeout=100):
    res=sp.run([str(cli),*map(str,a)],text=True,capture_output=True,timeout=timeout)
    if res.returncode:raise RuntimeError(res.stderr[-600:] or res.stdout[-600:])
    return res.stdout
def ssh(cmd,timeout=100):return tool('ssh','-s',name,'-i',key,'--',cmd,timeout=timeout)
def collect():
    ssh('cd '+remote+' && tar --exclude="refgrad-*.pt" -czf /content/synthetic-results.tgz output job.log')
    f=p/'corpus/results.tgz'
    tool('download','-s',name,'/content/synthetic-results.tgz',f,timeout=180)
    with tarfile.open(f) as a:a.extractall(p,filter='data')
def usage():
    m=tool('usage')
    return float(re.search(r'Current balance: ([\d.]+)',m)[1]),float(re.search(r'Usage rate: ([\d.]+)',m)[1])
start=time.monotonic();deadline=start+120;active=False;signals=0;collected=False
try:
    r=sp.run([str(Path.home()/'.local/bin/colab-connect'),'--gpu','L4','-s',name],text=True,capture_output=True,timeout=340)
    (p/'connection.log').write_text(r.stderr)
    if r.returncode:raise RuntimeError('L4 allocation failed: '+r.stderr[-200:])
    active=True
    (p/'gpu.json').write_text(r.stdout)
    bal,rate=usage();assert rate>0
    deadline=time.monotonic()+min(3.1,max(0,bal-309.18-.2))*3600/rate-90
    (p/'billing-start.json').write_text(json.dumps(dict(balance=bal,rate=rate,short_budget_cu=3.2)))
    tool('upload','-s',name,p/'corpus/job.tgz','/content/synthetic-job.tgz',timeout=180)
    print(ssh('mkdir -p '+remote+' && cd '+remote+' && tar xzf /content/synthetic-job.tgz && python -c "import torch,triton; print(torch.cuda.get_device_name(),torch.__version__,triton.__version__)"'),flush=True)
    check="import pathlib,json,hashlib;d=json.load(open('data.json'));assert all(hashlib.file_digest(open(pathlib.Path('corpus')/k,'rb'),'sha256').hexdigest()==v for k,v in d['hashes'].items())"
    import shlex
    ssh('cd '+remote+' && python -c '+shlex.quote(check))
    # Independent, short deadline on the VM as well as local budget observation.
    wall=max(1,int(deadline-time.monotonic()))
    guard="import time;time.sleep("+str(wall+30)+");from google.colab import runtime;runtime.unassign()"
    ssh('cd '+remote+" && (nohup python -c "+shlex.quote(guard)+" > guard.log 2>&1 </dev/null &); cd "+remote+" && (nohup sh -c 'timeout "+str(wall)+" python -u execute.py; echo $? > exit-code' >job.log 2>&1 </dev/null &)")
    while time.monotonic()<deadline:
        time.sleep(25)
        try:
            status=ssh('cd '+remote+' && tail -2 job.log && if test -f exit-code; then echo EXIT=$(cat exit-code); fi',timeout=25)
        except (RuntimeError,sp.TimeoutExpired) as exc:
            print('Observer unavailable; retain worker',type(exc).__name__,flush=True);continue
        print(status,flush=True)
        if 'EXIT=' in status:
            collect();collected=True
            if 'EXIT=0' not in status:raise RuntimeError('worker reported failure')
            break
    else:raise RuntimeError('Short budget limit')
finally:
    if active:
        if not collected:
            try:collect()
            except Exception:pass
        for _ in range(3):
            try:
                tool('stop','-s',name,timeout=90);break
            except Exception:time.sleep(2)
        print('final',usage(),flush=True)
