import json
from pathlib import Path
from tokenizers import Tokenizer
root=Path('outputs/dec18-pilot')
tok=Tokenizer.from_file(str(Path.home()/'.local/share/low-precision-llm/releases/reasoning-a100-20261209/assets/Qwen3-4B/tokenizer.json'))
edits={
'T0136':('For this square table, exactly four rotations preserve the seats, so the number of distinct arrangements is 8!/4.', 'distinct arrangements','different arrangements'),
'T0992':('Wait, a function bounded between -1 and 1 can reach both 1 and -1 at different points.', 'different points','distinct points'),
'T0314':('Alternatively, as a function composition, t(g(x)) = 3 - g(g(x)) = 3 - √(√x) = 3 - x^(1/4).','not necessary','not needed'),
'T0574':('So no, they do not intersect.','So yes','Indeed yes'),
'T0624':('the twelve meals together contained enough food for 18 people','was large enough','was big enough'),
'T0519':('So, the tower has height n!, which gives height 24 for n=4.','Therefore','Thus'),
'T0085':('The numerator does not affect the domain here: even a zero numerator gives a defined value wherever the denominator is nonzero','at some points','at certain points'),
'T0817':('Since A, H, D are collinear and B, H, E are collinear, angles AHD and BHE are not right angles.', 'Alternatively','Similarly'),
'T0090':('Similarly, 2R(x) is a linear polynomial that passes through (2, P(2)) and (3, P(3)).','passes through','goes through'),
'T0996':('An angle greater than 180 degrees is possible for a sector.', 'impossible for','impossible in'),
'T0414':('So the critical points under consideration satisfy x^2+y^2=1 and xy≥0; x and y can both be negative as well as both positive, and the axes are allowed.', 'lie on','are on'),
'T0934':('So the possible three-digit palindromes below 220 are 101, 111, 121, ..., 191, 202, and 212.', 'possible palindromes','candidate palindromes')}
out=[]
for r in map(json.loads,(root/'A-source.jsonl').read_text().splitlines()):
 k=r['blind_id'];fix,old,new=edits[k]; assert old in r['quote']; pre=r['stem']; q=r['quote']; alt=q.replace(old,new,1)
 n=lambda s:len(tok.encode(pre+s,add_special_tokens=False).ids)
 print(k,n(q),n(alt),n(fix))
 out.append(dict(id=r['problem_id'],source_blind_id=k,source_seed=int(r['seed']),question=r['question'],answer=r['answer'],original=pre+q,correct=pre+fix,paraphrase=pre+alt,original_tokens=n(q),paraphrase_tokens=n(alt)))
assert all(r['original_tokens']==r['paraphrase_tokens'] for r in out)
(root/'A.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in out))
