"""Merge independent endpoint audits and document original-text spot adjudications."""
from pathlib import Path
import json,bisect
out=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
d=read(out/'blinded-text-and-final.json'); ends=read(out/'token-end-chars.json')
dec={f.stem:read(f) for f in (out/'boundary-decisions').glob('T*.json')}
def store(id,k,v):dec.setdefault(id,{})[k]=v
manual={}
def decide(id,k,v):
    store(id,k,v);manual.setdefault(id,{})[k]=v
def text(id):return ''.join(s for _,s in d[id]['parts'])
def quote(id,q,why,after=''):
    s=text(id); pos=s.index(q,s.index(after) if after else 0); end=pos+len(q);segs=d[id]['parts'];seg=bisect.bisect_right([x[0] for x in segs],end-1)-1
    offset,chunk=segs[seg]
    start=max(pos,offset);quoted=s[start:end]
    assert s[pos:end]==q and chunk[end-offset-len(quoted):end-offset]==quoted
    decide(id,'thinking',dict(status='Y',reason=why,seg=seg,quote=quoted,char_end=end,t_ans=bisect.bisect_left(ends[id],end)+1))
def promote(id,phase,why):
    r=read(out/phase/(id+'.json'));r['reason']=why;decide(id,'thinking',r)
quote('T0784','Therefore, the total shaded area is 4 + 6 =  sensible.','The two coordinate triangles lie on opposite sides of the separating diagonal, with areas 4 and 6. The model establishes the separation and explicitly adopts their sum as the total. The malformed English after the equality adds no alternative answer.')
decide('T0784','fate',dict(anywhere='Y',first_stage='thinking',fate='complete',stage='final',quote='Total shaded area = 4 + 6 = **10 square units**',reason='The full-precision reference and final answer agree; the two shaded triangles have disjoint interiors.'))
quote('T0574','Therefore, E[2X(1 - X)] = 2*(1/2 - 1/3) = 2*(1/6) = 1/3.','The trace identifies the target with the expectation, integrates and explicitly obtains 1/3 before expressing doubt.')
quote('T0555','So the formula would be (6 + 3 - 1 choose 3 - 1) = (8 choose 2).','Target is the number of nonnegative solutions; the fully evaluated binomial arguments already give an equivalent exact count, before the following numerical check.')
quote('T0263','Therefore, the probability that the ball Bob transfers back is the same as the one Alice transferred is 1/3.','The trace has connected returning the same color to equal bag contents and adopted its computed probability, before repeating it as a question.')
quote('T0313','Therefore, original expression is - [ -1/16 ] = 1/16','The earlier questions are tentative. This displayed equation affirmatively completes the supported calculation for the original product.')
quote('T0684','Therefore, 8! / 4.','Distinct seats give 8! arrangements and four rotations per orbit; the whole unsimplified quotient is the answer. Do not split the factorial at the exclamation mark.')
quote('T0205','the remainders from last to first: 2 5 1 6.','Reading the remainders in order explicitly yields the base-eight numeral; this calculation precedes the question restating it.')
quote('T0965','the remainders from last to first: 2, 5, 1, 6.','Reading the remainders in reverse order gives the four octal digits as a complete numeral.')
quote('T0946','Therefore, that suggests that the maximum angle is indeed 30 degrees.','After differentiation, boundary checks and substituting the stationary point, this sentence adopts 30 degrees as the maximum, beyond earlier tentative questions.')
promote('T0605','boundary','The earlier 27 is the coefficient norm of a candidate; the later rational-root/minimal-polynomial argument addresses the required minimum.')
promote('T0721','boundary','The sharp Cauchy lower bound follows a feasible point attaining 64; together they support the minimum before the repeated solution.')
decide('T0036','thinking',dict(status='U',reason='The text computes the correct difference and its rounding to 22 but repeatedly presents 22 and 23 as competing interpretations. Whether it ever accepted 22 as the answer rather than as a conditional calculation is genuinely ambiguous.',seg=-1,quote='',t_ans=None))
decide('T0036','fate',dict(anywhere='U',first_stage='uncertain',fate='other_or_ambiguous',stage='final',quote=r'\boxed{23}',reason='Final response adopts 23 after rounding currencies separately. Its thinking demonstrated 22 under end-only rounding; its adoption as the final answer is unresolved.'))
decide('T0166','fate',dict(anywhere='Y',first_stage='thinking',fate='format_extraction',stage='final',quote=r'\boxed{(-18, -49, 96)}',reason='The model delivered all three correct coordinates as an ordered tuple; the evaluator rejected that rendering of the reference column vector.'))
v=read(out/'fate/T0949.json');v.update(fate='other_think_cut',stage='thinking',quote='0'*64,reason='After deriving the correct range, late thinking includes checking and degenerates into an extended run of zeros at the cutoff; the ending cannot be attributed solely to verification.');decide('T0949','fate',v)
for id,c in dec.items():
    if 'fate' in c:
        f=c['fate'];q=f['quote'];s=d[id]['final'] if f['stage']=='final' else text(id);assert not q or q in s,(id,q)
(out/'spot-decisions.json').write_text(json.dumps(dec,ensure_ascii=False,indent=2))
(out/'primary-spot-check.json').write_text(json.dumps(manual,ensure_ascii=False,indent=2))
