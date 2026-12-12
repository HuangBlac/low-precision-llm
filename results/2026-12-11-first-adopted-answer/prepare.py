from pathlib import Path
import json,hashlib,csv
out=Path(__file__).resolve().parent
previous=out.parent/'2026-12-10-dev-natural-first-error'
base=out.parent/'2026-12-09-v03-phase0'
w=Path(Path('/tmp/lp-first-error-1210-work').read_text().strip())
def rows(p):return map(json.loads,p.open())
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(w/'blind.jsonl')==(previous/'blinded-input.sha256').read_text().strip()
keys={(r['problem_id'],r['model'],r['seed']):r for r in rows(previous/'pairing-key.jsonl')}
blind={r['id']:r for r in rows(w/'blind.jsonl')}
offsets=read(w/'offsets.json')
errors={r['blind_id']:r for r in csv.DictReader((previous/'first-error-evidence.csv').open())}
hashes=read(previous/'source-hashes.json')
meta={}; stored={}; bounds={}
for folder in ['full','seed2']:
    seed=read(base/folder/'run_config.json')['spec']['seed']
    models=['bf16','w3a16_gptq_cot']; tables=[]
    for model in models:
        path=base/folder/f'predictions_{model}.jsonl'
        assert sha(path)==hashes[str(path.relative_to(out.parents[1]))]
        tables.append({r['problem_id']:r for r in rows(path)})
    for pid,b in tables[0].items():
        q=tables[1][pid];delta=q['thinking_tokens']-b['thinking_tokens']
        if not b['correct_complete']:continue
        A=not q['correct_complete']
        if not A and delta<1024:continue
        for model,r in zip(models,[b,q]):
            if A and model=='bf16':continue
            id=keys[pid,model,seed]['blind_id'];v=blind[id]
            text,sep,final=r['completion'].partition('</think>')
            text=text.removeprefix('<think>')
            assert text==''.join(s for _,s in v['parts'])
            assert len(offsets[id])==r['thinking_tokens'] and offsets[id][-1]==len(text)
            meta[id]=dict(pid=pid,model=model,seed=seed,ledger='A' if A else 'B',L=r['thinking_tokens'],finish=r['finish_reason'],closed=bool(sep),boxed=r['boxed_answer'],first_error=errors[id])
            stored[id]=dict(question=v['question'],reference=v['reference'],parts=v['parts'],final=final)
            bounds[id]=offsets[id]
assert len(meta)==183 and sum(r['ledger']=='A' for r in meta.values())==33
for name,data in [('key',meta),('blinded-text-and-final',stored),('token-end-chars',bounds)]: (out/(name+'.json')).write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')))
