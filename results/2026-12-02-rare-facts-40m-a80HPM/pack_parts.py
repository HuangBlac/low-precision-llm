from pathlib import Path
import gzip,json
from concurrent.futures import ThreadPoolExecutor
p=Path(__file__).resolve().parent
c=p/'corpus'
m=json.loads((p/'mixed-manifest.json').read_text())
parts=c/'parts';parts.mkdir(exist_ok=True)
size=24*1024*1024
source=c/'mixed.u16'
def part(i):
 with source.open('rb') as f:
    f.seek(i*size);b=f.read(size)
    (parts/f'{i:04d}.gz').write_bytes(gzip.compress(b,compresslevel=1,mtime=0))
with ThreadPoolExecutor(4) as pool:list(pool.map(part,range((source.stat().st_size+size-1)//size)))
(parts/'stream').write_text(m['mix_sha256'])
