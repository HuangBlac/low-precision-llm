"""Remove option-code remapping to measure only selection of the ending-year cell."""
from pathlib import Path
from decimal import Decimal
import hashlib,json,random,re,sys

root=Path(__file__).resolve().parent
src=Path(sys.argv[1])
cases=[json.loads(l) for l in (src/'cases.jsonl').read_text().splitlines()]
rng=random.Random(174438191)
left_order={}
for split in ('train','dev','test'):
    subset=[r['page'] for r in cases if r['split']==split]
    rng.shuffle(subset)
    for i,page in enumerate(subset):
        left_order[page]=[1,2] if i%2==0 else [2,1]
for r in cases:
    def fields(g):
        q=r['prompts'][g].splitlines()[3]
        m=re.fullmatch(r'What was the change in (.+) from (\d{4}) to (\d{4})\? Choose the calculation\.',q)
        assert m
        return m.groups()
    name,start,latest=fields('usual')
    _,_,earlier=fields('variant')
    columns={2:(latest,r['options'][r['gold']['usual']]),1:(earlier,r['options'][r['gold']['variant']])}
    order=left_order[r['page']]
    assert columns[2][1][1]==columns[1][1][1]
    table=f"{name}\nStart {start}: {columns[2][1][1]}\n"
    table+='\n'.join(f"{side}: {columns[col][0]} = {columns[col][1][0]}" for side,col in zip(('Left','Right'),order))
    r['prompts']={g:table+f"\nChange from {start} to {columns[col][0]}. Select the ending column for the calculator.\nColumn:" for g,col in [('usual',2),('variant',1)]}
    r['options']=[columns[col][1] for col in order]
    r['gold']={g:order.index(col) for g,col in [('usual',2),('variant',1)]}
    r['option_semantics']=[[0,col] for col in order]
    r['target_row']=0
    for g,j in r['gold'].items():
        end,base=r['options'][j]
        assert Decimal(end)-Decimal(base)==Decimal(r['gold_answers'][g])
(root/'cases.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in cases))
audit=json.loads((src/'data-audit.json').read_text())
audit.update(parent_cases_sha256=audit['cases_sha256'], cases_sha256=hashlib.sha256((root/'cases.jsonl').read_bytes()).hexdigest())
(root/'data-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
