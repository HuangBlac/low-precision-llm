"""Keep a single authorised remote pair running and collect success or failure."""
import subprocess as sp,sys,time,tarfile,json,re,hashlib,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
p=Path(__file__).resolve().parent
name=sys.argv[1];allowed={'facts40m-a100','facts40m-l4','facts40m-h100','facts40m-g4','facts40m-t4'}
assert name in allowed
cli=str(Path.home()/'.local/bin/colab');key=str(Path.home()/'.config/colab-cli/ssh/colab_ed25519')
remote='/content/facts40'
def tool(*a,timeout=150):
    return sp.check_output([cli,*a],stderr=sp.STDOUT,text=True,timeout=timeout)
def ssh(cmd,timeout=100):
    return tool('ssh','-s',name,'-i',key,'--',cmd,timeout=timeout)
def get(remote_file,local):
    for attempt in range(4):
        try:return tool('download','-s',name,remote_file,str(local),timeout=150)
        except Exception:
            if attempt==3:raise
            time.sleep(3*(attempt+1))
def snapshot():
    print(ssh('cd '+remote+' && tar czf /content/answer40.tgz output training.log'),flush=True)
    dst=p/'corpus'/'answer40.tgz'
    get('/content/answer40.tgz',dst)
    with tarfile.open(dst) as a:a.extractall(p,filter='data')
def backup(step):
    r=f'{remote}/backups/{step}'
    local=p/'corpus'/'restart'/str(step);local.mkdir(parents=True,exist_ok=True)
    get(r+'/ready.json',local/'ready.json')
    info=json.loads((local/'ready.json').read_text())
    def part(n):
        dst=local/n
        for _ in range(2):
            if dst.exists() and hashlib.sha256(dst.read_bytes()).hexdigest()==info[n]:return
            get(r+'/'+n,dst)
        assert hashlib.sha256(dst.read_bytes()).hexdigest()==info[n]
    with ThreadPoolExecutor(4) as pool:list(pool.map(part,info))
    print('Downloaded resumable paired checkpoint',step,flush=True)
    (local/'complete').touch()
    # Both files and hashes are now on the Mac; avoid filling the ephemeral GPU disk.
    ssh(f'cd {remote} && rm -r backups/{int(step)}')
    for old in local.parent.iterdir():
        if old.is_dir() and (old/'complete').exists() and int(old.name)<step:shutil.rmtree(old)
done=False;worker_exited=False;last_backup=0;miss=0
try:
    print(ssh('cd '+remote+" && (nohup sh -c 'python -u train_pair.py; echo $? > exit-code' >training.log 2>&1 </dev/null & echo $! > worker.pid)"),flush=True)
    while True:
        try:
            status=ssh('cd '+remote+' && (cat output/progress.json 2>/dev/null || true) && echo && if test -f exit-code; then echo EXIT=$(cat exit-code); tail -15 training.log; fi && find backups -name ready.json 2>/dev/null; true')
            miss=0
        except Exception as ex:
            miss+=1;print(type(ex).__name__,miss,flush=True)
            # Observer loss is not a remote exit. The independent budget guard
            # owns cost-based shutdown; SSH transport errors never release a VM.
            if miss>=8:
                try:
                    active=tool('sessions',timeout=40)
                except Exception:
                    time.sleep(30);continue
                if f'[{name}]' not in active and 'No active sessions found on server' in active:
                    raise RuntimeError('Server reports no active session; recover from the durable pair') from ex
            time.sleep(min(45,5*miss));continue
        print(time.strftime('%Y-%m-%d %H:%M:%S'),status,flush=True)
        (p/'live-status.txt').write_text(status)
        for step in sorted(map(int,re.findall(r'backups/(\d+)/ready.json',status))):
            if step>last_backup:
                snapshot();backup(step);last_backup=step
        if 'EXIT=' in status:
            worker_exited=True
            snapshot()
            assert 'EXIT=0' in status and (p/'output/complete').exists(), status
            done=True;break
        time.sleep(45)
finally:
    if not done:
        try:snapshot()
        except Exception:pass
    for attempt in range(3 if worker_exited else 0):
        try:
            print(tool('stop','-s',name),flush=True);(p/'released').touch();break
        except Exception:time.sleep(3)
    print(tool('usage'),flush=True)
