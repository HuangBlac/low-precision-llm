import json,sys,concurrent.futures
from pathlib import Path
base=Path(__file__).resolve().parent
p=base/'blind-B'
orig=Path('results/2026-12-11-v03-phase2a-independent/grade_independent.py').read_text()
rubric=orig.split('rubric="""',1)[1].split('"""',1)[0]
sys.path.insert(0,'/var/folders/y_/fstnz2m16zx660md2dmzwv2w0000gn/T/shared-step.8DwbJ8')
from api import call
def grade(batch):
 rows=call(rubric+' Independently recompute every arithmetic equality including units. Before labeling E, check if the preceding distinct inference in the continuation (including the first equality of a chain) is a new correct step. A later wrong calculation does not change that first decision. Before labeling C, check the text before the quote for earlier adopted errors. Use U for genuinely unresolved boundaries. Never infer a decision from a later final answer.',batch,effort='high',cap=9000)['rows']
 assert {v[0] for v in rows}=={v['id'] for v in batch}
 for v in rows:(out/(v[0]+'.json')).write_text(json.dumps(v,ensure_ascii=False))
out=p/'arithmetic-audit';out.mkdir(exist_ok=True)
data=[r for r in map(json.loads,(p/'blind.jsonl').read_text().splitlines()) if not (out/(r['id']+'.json')).exists()]
with concurrent.futures.ThreadPoolExecutor(6) as pool:list(pool.map(grade,[data[i:i+4] for i in range(0,len(data),4)]))
