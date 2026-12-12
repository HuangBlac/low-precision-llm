"""Assemble the human-reviewed reading notes, original anchors and source line numbers."""
from pathlib import Path
from collections import Counter,defaultdict
import json,csv,bisect
from read_pairs import cases,prevs,offsets,out
original=out.parent/'2026-12-09-v03-phase0'
loc={}
for sub,seed in [('full',135725581),('seed2',174438191)]:
    for model in ['bf16','w3a16_gptq_cot']:
        f=original/sub/f'predictions_{model}.jsonl'
        for i,line in enumerate(f.open(),1):loc[(json.loads(line)['problem_id'],seed,model)]=(f,i)
notes={}
for line in (out/'primary-reading.txt').read_text().splitlines():
    id,tag,note=line.split('|');assert id not in notes;notes[id]=(tag,note)
assert set(notes)==set(cases)
add={
('A05','bf16'):'Therefore, the answer is λ ∈ (3, 4].',
('A06','w3'):'3 (hair) * 2 (eyebrows) * 1 (eyes) * 2 (ears) * 2 (lips) * 2 (shoes) = 48.',
('A11','w3'):'Starting on day 5, the next day is 5 + 3 = 8, then 11, 14, 17, 20, 23, 26, 29.',
('A13','bf16'):'45 + 2 is 47. Then 47 - 5 is 42. Then 42 + 5 is 47.',
('B22','bf16'):'N = d_0*10^0 + d_1*10^1 + d_2*10^2',
('B27','bf16'):'if I can figure out whether the exponent is even or odd',
('B29','w3'):'Therefore, x^6 = 13536 - 0.00472 ≈ 13535.99528.',
('B30','bf16'):'Okay, so the x-coordinate is 15. Now let me do the same for the y-coordinate.',
}
tags=defaultdict(Counter); result=[];outlines=['# 51 对自然轨迹的逐题引句','','A 为未观察到 W3 达成受支撑答案的 21 对，B 为首次解出前增量大于解出后增量的 30 对。各条均匹配同题同种子。B 的引句窗口截止各模型自己的首次解出，A 读取两边全部思考；“结束”指相应窗口结束。主要观察为原文初读后的归纳，各条可同时含有别的行为。下列坐标为思考段内从 1 起的 token 位置。','']
for id,r in cases.items():
    ent=json.loads((out/'paired-reads'/(id+'.json')).read_text());tag,note=notes[id];tags[r['group']][tag]+=1
    o=dict(id=id,group=r['group'],problem_id=r['pid'],seed=r['seed'],primary=tag,contrast=note,delta_pre=r['delta_pre'],sides={})
    outlines.extend(['## '+id+' · '+r['pid']+' · '+str(r['seed']),'',note,''])
    for j,(name,slot,m) in enumerate([('bf16','b','bf16'),('w3','w','w3a16_gptq_cot')]):
        bl=r['ids'][j]; seq=r['parts'][r[slot]];raw=''.join(x[1] for x in seq); ends=offsets[bl]; ev=ent[name]['evidence'][:]
        if (id,name) in add:
            q=add[id,name];p=raw.index(q);end=p+len(q)
            ev.append(dict(quote=q,start=bisect.bisect_right(ends,p)+1,end=bisect.bisect_left(ends,end)+1))
        ev=sorted(ev,key=lambda z:z['start'])
        src,i=loc[r['pid'],r['seed'],m]
        o['sides'][name]=dict(id=bl,evidence=ev,source=src.relative_to(out.parents[1]).as_posix(),line=i)
        outlines.extend([('BF16' if name=='bf16' else 'W3')+'：',''])
        for e in ev:
            assert e['quote'] in raw and e['end']<= (prevs[bl]['t_ans'] if r['group']=='B' else len(ends))
            outlines.append('- 第 '+str(e['start'])+'–'+str(e['end'])+' 个 token：`'+e['quote'].strip().replace('\n',' ').replace('`','ʼ')+'`')
        outlines.extend(['',f'[原始生成文件](../2026-12-09-v03-phase0/{src.parent.name}/{src.name})（第 {i} 行）',''])
    result.append(o)
(out/'paired-evidence.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in result))
(out/'逐题引句.md').write_text('\n'.join(outlines)+'\n')
bg={x['problem_id'] for x in result if x['group']=='B'};ag={x['problem_id'] for x in result if x['group']=='A'}
summary=dict(scope='Exploratory primary reading (one main observation per pair); directional occurrence counts in an outcome-selected sample, not causal attribution.',pairs={'A':21,'B':30},unique_tasks={'A':len(ag),'B':len(bg),'union':len(ag|bg)},shared_tasks=sorted(ag&bg),primary_counts=tags,examples={})
for id,phrase in [('A13','47 - 5 is 42?'),('B30','8 + 7 is 15?')]:
    r=cases[id];summary['examples'][id]=dict(literal=phrase,**{s:''.join(v[1] for v in r['parts'][r[k]]).count(phrase) for s,k in [('bf16','b'),('w3','w')]})
summary['B_by_existing_error_label']=dict(Counter(r['W3_error_group'] for r in csv.DictReader((out.parent/'2026-12-11-first-adopted-answer/ledger-B.csv').open()) if r['delta_pre'] and int(r['delta_pre'])>int(r['delta_post'])))
(out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print(json.dumps(summary,ensure_ascii=False,indent=2))
