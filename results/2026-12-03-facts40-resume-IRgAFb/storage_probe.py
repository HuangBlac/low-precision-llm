from coordinator_drive import req,api,p
import json,requests,time,hashlib,random
folder=json.loads((p/'drive-folder.json').read_text())['id']
u='https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&fields=id,size,md5Checksum'
with req(u,'POST',dict(name='storage-preflight.txt',parents=[folder])) as r:url=r.headers['Location']
content=b'Upload test for private paired training checkpoint.\n'
for wait in (0,5,12,25,55,75,100):
    time.sleep(wait)
    r=requests.put(url,data=content,headers={'Content-Range':f'bytes 0-{len(content)-1}/{len(content)}'},timeout=25)
    print('storage preflight',r.status_code,flush=True)
    if r.status_code in (200,201):
        assert r.json()['md5Checksum']==hashlib.md5(content).hexdigest()
        (p/'storage-preflight.json').write_text(json.dumps(dict(ok=True,size=len(content))))
        break
    if r.status_code not in (403,429,500,502,503,504):raise RuntimeError(f'Drive HTTP {r.status_code}')
else: raise RuntimeError('Shared Drive API quota still exhausted')
