"""Save the most recent resumable pair periodically for transfer to the Mac."""
from pathlib import Path
import os,subprocess,sys
p=Path(__file__).resolve().parent
step=int(sys.argv[1]);snap=p/'backups'/str(step);snap.mkdir(parents=True,exist_ok=True)
# train_pair replaces each state atomically. Hard links keep this exact generation.
for mode in ['bf16','nvfp4']:
    link=snap/(mode+'.pt')
    if not link.exists():os.link(p/'ckpt'/(mode+'.pt'),link)
with (snap/'small.tgz').open('wb') as f:
    subprocess.run(['tar','czf','-','output'],cwd=p,stdout=f,check=True)
# Copy-freeze complete; stream the state to small independently downloadable files.
with subprocess.Popen(['tar','cf','-','bf16.pt','nvfp4.pt','small.tgz'],cwd=snap,stdout=subprocess.PIPE) as tar:
    subprocess.run(['split','-b','24M','-d','-a','3','-','part-'],cwd=snap,stdin=tar.stdout,check=True)
    assert tar.wait()==0
import hashlib,json
meta={}
for f in sorted(snap.glob('part-*')):
    with f.open('rb') as h:meta[f.name]=hashlib.file_digest(h,'sha256').hexdigest()
(snap/'ready.json').write_text(json.dumps(meta))
