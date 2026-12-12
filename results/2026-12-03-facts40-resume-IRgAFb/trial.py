"""Execute only a 16 -> 17 cross-instance acceptance, never the full experiment."""
import argparse,datetime,json,os,re,subprocess,time
from pathlib import Path
from coordinator_drive import metadata,durable_latest
p=Path(__file__).resolve().parent
cli=Path.home()/'.local/bin/colab'; key=Path.home()/'.config/colab-cli/ssh/colab_ed25519'
remote='/content/ckpt-proof'
start_balance=353.73
def invoke(args,timeout=100,**kw):
    return subprocess.run(list(map(str,args)),stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=timeout,**kw)
def checked(args,timeout=100,**kw):
    cp=invoke(args,timeout,**kw)
    if cp.returncode: raise RuntimeError(f'{Path(str(args[0])).name} {args[1]} exited {cp.returncode}: '+cp.stderr.decode(errors='replace')[-400:])
    return cp.stdout
def ssh(name,command,**kw):return checked([cli,'ssh','-s',name,'-i',key,'--',command],**kw)
def up(n,f,d):return checked([cli,'upload','-s',n,str(f),d],timeout=150)
def down(n,r,l):return checked([cli,'download','-s',n,remote+'/'+r,str(l)],timeout=90)
def fallback_copy(n):
    """Keep an off-VM copy if Drive rejects a finished archive."""
    import hashlib,tarfile
    from concurrent.futures import ThreadPoolExecutor
    parts=p/'corpus'/'fallback';parts.mkdir(exist_ok=True)
    remote_parts=remote+'/fallback-parts'
    text=ssh(n,'cd '+remote+' && test -s paired.tar && mkdir -p fallback-parts && split -b 24M -d -a 3 paired.tar fallback-parts/part- && cd fallback-parts && sha256sum part-*',timeout=150).decode()
    hashes=dict((line.split()[1],line.split()[0]) for line in text.splitlines())
    assert hashes and all(re.fullmatch(r'part-[0-9]{3}',key) for key in hashes)
    def part(key):
        dst=parts/key
        for i in range(3):
            try:
                checked([cli,'download','-s',n,remote_parts+'/'+key,str(dst)],timeout=120)
                if hashlib.sha256(dst.read_bytes()).hexdigest()==hashes[key]:return
            except Exception:pass
        raise RuntimeError('Failed off-VM transfer: '+key)
    with ThreadPoolExecutor(4) as pool:list(pool.map(part,hashes))
    with (parts/'paired.tar.tmp').open('wb') as out:
        import shutil
        for key in sorted(hashes):
            with (parts/key).open('rb') as inp:shutil.copyfileobj(inp,out)
    (parts/'paired.tar.tmp').replace(parts/'paired.tar')
    (parts/'complete.json').write_text(json.dumps(hashes))
    print('Recovered immutable local archive after cloud write failure',flush=True)
def usage():
    msg=checked([cli,'usage'],timeout=35).decode()
    return float(re.search(r'Current balance: ([\d.]+)',msg)[1]),float(re.search(r'Usage rate: ([\d.]+)',msg)[1])
def release(n):
    # Only our dedicated test VMs. Confirm actual server-side disappearance.
    for i in range(5):
        msg=checked([cli,'sessions']).decode()
        if f'[{n}]' not in msg:return
        invoke([cli,'stop','-s',n],timeout=80)
        time.sleep(3)
    raise RuntimeError('Could not confirm release '+n)
def run(phase,card):
    n='facts40-proof-'+phase
    assert phase in ['a','b']
    flag=p/f'connect-{phase}.json'
    if not flag.is_file() or not flag.read_text().strip():
        proc=invoke([Path.home()/'.local/bin/colab-connect','--gpu',card,'-s',n],timeout=350)
        (p/f'connect-{phase}.log').write_bytes(proc.stderr)
        if proc.returncode:raise RuntimeError(f'{card} allocation failed before test')
        flag.write_bytes(proc.stdout)
    assert json.loads(flag.read_text())['session']==n
    bal,rate=usage();print(n,'connected',bal,rate,flush=True)
    if rate<=0 or start_balance-bal>=1.8:
        release(n);raise RuntimeError('No verified short-trial budget')
    # Both VMs share a separate 2 CU ceiling, inside the user's existing cap.
    deadline=time.monotonic()+min(1200,(1.80-(start_balance-bal))*3600/rate)
    try:
        up(n,p/'corpus/job.tgz','/content/recovery-test.tgz')
        ssh(n,'mkdir -p '+remote+' && cd '+remote+' && tar xzf /content/recovery-test.tgz')
        # Local machine can disconnect after launch. Remote guard uses Colab's
        # authorised session termination API if the test outlives its wall budget.
        guard="import time;time.sleep("+str(max(10,int(deadline-time.monotonic())))+");from google.colab import runtime;runtime.unassign()"
        import shlex
        ssh(n,'cd '+remote+' && (nohup python -c '+shlex.quote(guard)+' >guard.log 2>&1 </dev/null & echo $! >guard.pid)')
        if phase=='a':
            with (p/'corpus/ticket-16').open('rb') as f:
                ssh(n,'umask 077 && cat >/dev/shm/facts40-ticket',stdin=f)
        else:
            loc=durable_latest();assert loc['step']==16
            (p/'drive-locator.json').write_text(json.dumps(loc,indent=2))
            up(n,p/'drive-locator.json',remote+'/drive-locator.json')
            run=invoke([Path.home()/'.local/bin/colab-drive','-s',n,'--','python',remote+'/fetch_pair.py'],timeout=min(600,max(5,deadline-time.monotonic())))
            if run.returncode:
                (p/'restore-error.log').write_bytes(run.stderr[-2000:]);raise RuntimeError('Drive restore failed')
            print('Read and checked archive on replacement VM',flush=True)
        command='source' if phase=='a' else 'restored'
        ssh(n,'cd '+remote+" && (nohup sh -c 'python -u accept.py "+command+"; echo $? >exit-code' >train.log 2>&1 </dev/null &)")
        from monitor import wait_for_worker
        polls=0
        def probe():
            nonlocal polls
            polls+=1
            if phase=='b' and polls<=8:raise OSError('injected observer outage')
            try:return ssh(n,'cd '+remote+' && if test -f exit-code; then cat exit-code; else echo running; fi',timeout=35).decode().strip()
            except subprocess.TimeoutExpired as exc:raise TimeoutError('SSH observation timed out') from exc
        try:wait_for_worker(probe,deadline,lambda msg:print(msg,flush=True),delay=3)
        except RuntimeError:
            down(n,'train.log',p/f'train-{phase}.log')
            if phase=='a':fallback_copy(n)
            raise
        down(n,'train.log',p/f'train-{phase}.log')
        if phase=='a':
            for file in ['reference.json','persisted-16.json']:down(n,file,p/file)
            rec=json.loads((p/'persisted-16.json').read_text());info=metadata(rec['id'])
            assert int(info['size'])==rec['size'] and info['md5Checksum']==rec['md5'] and not info['trashed']
            print('Private Drive confirmed',rec['size'],'bytes',flush=True)
        else:
            down(n,'acceptance.json',p/'acceptance.json')
            assert json.loads((p/'acceptance.json').read_text())['passed']
    finally:
        # This acceptance has an explicit bounded termination policy; never
        # infer a training crash or call stop merely because SSH probes fail.
        release(n)
        print('Released',n,'usage',usage(),flush=True)
if __name__=='__main__':
    import sys
    run(sys.argv[1],sys.argv[2])
