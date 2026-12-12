from pathlib import Path
import json,subprocess,sys
p=Path(__file__).resolve().parent;out=p/'output';out.mkdir(exist_ok=True)
choice=json.loads((p/'micro-selection.json').read_text());choice['benchmark_source']='2026-12-03-synthetic-40m-HCNXih'
(out/'selected.json').write_text(json.dumps(choice))
assert choice['microbatches']==8 and not choice['forward_cache']
for m in ['bf16','nvfp4']:
    subprocess.run([sys.executable,'-Bu',str(p/'run.py'),'train',m,str(choice['microbatches'])],check=True)
(out/'complete').write_text('pair complete')
