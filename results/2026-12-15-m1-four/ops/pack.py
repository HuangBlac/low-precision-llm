import hashlib,sys,zipfile,os
from pathlib import Path
arm=sys.argv[1]
assert arm in ("gptq","awq","cot","wiki")
base=Path(arm)
label={'cot':'W3A16-GPTQ-MATH','wiki':'W3A16-GPTQ-WIKI'}.get(arm,'W4A16-'+arm.upper())
target=Path(f'Qwen3-4B-{label}-20261215.zip')
assert not target.exists()
tmp=target.with_suffix('.tmp')
with zipfile.ZipFile(tmp,"x",allowZip64=True,compression=zipfile.ZIP_STORED) as out:
 for path in sorted(base.rglob('*')):
  if path.is_file():
   out.write(path)
with zipfile.ZipFile(tmp) as z:
 assert not z.testzip()
 for line in (base/'SHA256SUMS').read_text().splitlines():
  h,n=line.split('  ',1)
  with z.open(arm+'/'+n) as f:
   assert hashlib.file_digest(f,'sha256').hexdigest()==h
with tmp.open('rb') as f:
 digest=hashlib.file_digest(f,'sha256').hexdigest()
tmp.rename(target)
print(digest,'',target.name,flush=True)
