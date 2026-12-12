"""Download the committed file from private Drive on the replacement VM."""
from pathlib import Path
import time,json,sys
from google.auth.transport.requests import AuthorizedSession
from colab_drive_auth import credentials
from vault import restore
p=Path(__file__).resolve().parent
receipt=json.loads((p/'drive-locator.json').read_text())
URL='https://www.googleapis.com/drive/v3/files/'+receipt['id']
sess=AuthorizedSession(credentials())
for attempt in range(6):
    with sess.get(URL,params={'alt':'media'},stream=True,timeout=(20,180)) as r:
        if r.status_code in (403,429,500,502,503,504):
            if attempt==5:r.raise_for_status()
            time.sleep(2**(attempt+1));continue
        r.raise_for_status()
        with (p/'recovered.tar').open('wb') as f:
            for chunk in r.iter_content(4*1024*1024):f.write(chunk)
        break
restore(p,p/'recovered.tar',receipt)
print('checkpoint restored and hashes verified',flush=True)
