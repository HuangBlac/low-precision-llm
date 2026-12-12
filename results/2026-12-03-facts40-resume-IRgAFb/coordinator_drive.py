"""On the Mac only: issue a write-only resumable session or retrieve metadata."""
import hashlib,json,os,runpy,sys,urllib.request,urllib.parse,subprocess
from pathlib import Path
p=Path(__file__).resolve().parent
lib=runpy.run_path(str(Path.home()/'.local/bin/colab-drive'))
def req(url,method='GET',body=None,headers=None):
    access=lib['access']()['access_token']
    obj=urllib.request.Request(url,method=method,data=None if body is None else json.dumps(body).encode(),
            headers={'Authorization':'Bearer '+access,'Content-Type':'application/json',**(headers or {})})
    from urllib.error import HTTPError, URLError
    import time
    for attempt in range(5):
        try:return urllib.request.urlopen(obj,timeout=50)
        except HTTPError as exc:
            try:
                reason=json.load(exc)['error']['errors'][0]['reason']
            except Exception:reason='unknown'
            print('Drive HTTP',exc.code,reason,flush=True)
            if reason not in ('rateLimitExceeded','userRateLimitExceeded') and exc.code not in (429,500,502,503,504):raise
            if attempt==4:raise
            time.sleep(2**(attempt+1))
        except (URLError,TimeoutError) as exc:
            print('Drive connection unavailable',type(exc).__name__,flush=True)
            if attempt==4:raise
            time.sleep(2**(attempt+1))
api='https://www.googleapis.com/drive/v3/files'
def provision(step):
    folder=p/'drive-folder.json'
    if not folder.exists():
        with req(api+'?fields=id,name', 'POST',dict(name=p.name,mimeType='application/vnd.google-apps.folder')) as r:
            folder.write_bytes(r.read())
    fid=json.loads(folder.read_text())['id']
    url='https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&fields=id,size,md5Checksum'
    with req(url,'POST',dict(name=f'paired-{step:05d}.tar',parents=[fid]),{'X-Upload-Content-Type':'application/x-tar'}) as r:ticket=r.headers['Location']
    dst=p/'corpus'/f'ticket-{step}'
    fd=os.open(dst,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'w') as f:f.write(ticket)
    print('Prepared scoped upload ticket for',step)
def metadata(file_id):
    with req(api+'/'+file_id+'?fields=id,name,size,md5Checksum,parents,trashed') as r:return json.load(r)
def durable_latest():
    folder=json.loads((p/'drive-folder.json').read_text())['id']
    q=f"'{folder}' in parents and trashed = false"
    params={'q':q,'fields':'nextPageToken,files(id,name,size,md5Checksum)','pageSize':100}
    import re
    candidates=[]
    while True:
        with req(api+'?'+urllib.parse.urlencode(params)) as r:page=json.load(r)
        for obj in page['files']:
            match=re.fullmatch(r'paired-([0-9]+)\.tar',obj['name'])
            if match and int(obj.get('size',0)) and obj.get('md5Checksum'):
                candidates.append(dict(step=int(match[1]),id=obj['id'],size=int(obj['size']),md5=obj['md5Checksum']))
        if not page.get('nextPageToken'):break
        params['pageToken']=page['nextPageToken']
    if not candidates:raise RuntimeError('No complete persistent pair')
    highest=max(row['step'] for row in candidates)
    latest=[row for row in candidates if row['step']==highest]
    if len({row['md5'] for row in latest})!=1:raise RuntimeError('Conflicting artifacts at the same step')
    return latest[0]
if __name__=='__main__':provision(int(sys.argv[1]))
