"""Release only our named session before the cumulative 50-CU ceiling."""
from pathlib import Path
import time,json,re,sys,subprocess
root=Path(__file__).resolve().parent
cli=str(Path.home()/'.local/bin/colab');name=sys.argv[1]
assert name in ('facts40m-l4','facts40m-a100','facts40m-h100','facts40m-g4','facts40m-t4')
def run(*a):return subprocess.check_output([cli,*a],text=True,stderr=subprocess.STDOUT,timeout=40)
start=time.time();deadline=start+600;active=False
while not (root/'released').exists():
    try:
        counts=run('usage')
        rate=float(re.search(r'Usage rate: ([\d.]+)',counts)[1])
        bal=float(re.search(r'Current balance: ([\d.]+)',counts)[1])
        if rate>0:
            remaining=bal-(359.18-50)-1.
            if not active:
                deadline=start+max(0,remaining)*3600/rate
            active=True
            deadline=min(deadline,time.time()+max(0,remaining)*3600/rate)
        (root/'billing-latest.json').write_text(json.dumps(dict(balance=bal,rate=rate,deadline=deadline,time=time.time())))
        if active and rate==0:break
    except Exception as e:print(type(e).__name__,flush=True)
    if time.time()>=deadline:
        try:print(run('stop','-s',name),flush=True);break
        except Exception as e:print(type(e).__name__,flush=True)
    time.sleep(30)
