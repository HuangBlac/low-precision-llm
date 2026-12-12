import json
from pathlib import Path
p=Path(__file__).parent
def read(f):return [json.loads(l) for l in f.read_text().splitlines()]
text={r['id']:r['text'] for r in read(p/'blind-B/blind.jsonl')}
revisions={
'P0007':('E','45 hours is 1 day and 9 hours.','24 + 9 = 33.'),
'P0053':('E','45 hours later is 45 hours = 1 day and 9 hours.','24 + 9 = 33.'),
'P0057':('E','45 hours is 1 day and 9 hours.','24 + 9 = 33.'),
'P0049':('C',r'$x+45^\circ=180^\circ k$','Solving the sine-zero case gives the general angle; the subsequent subtraction is a distinct, later error.'),
'P0073':('C','x = 5.7 / 99','The prefix establishes 99x = 5.7; isolating x is a new valid inference. A subsequent decimal conversion is wrong.'),
'P0016':('C','The numerator has (x - 3)^2, so the x - 3 in the denominator cancels, leaving one factor of x - 3 in the denominator.','Explicit cancellation of two out of three factors explains the leftover term before the wrong asymptote.'),
'P0009':('C','The centroid divides each median in the ratio 2:1.','The new centroid ratio is a correct geometrical fact applied in the next sentence, where the wrong segment is used.'),
'P0022':('C','C_{k+1}/C_k = [C(50, k+1) * 3^{50 - (k+1)}] / [C(50, k) * 3^{50 - k}]','Expanding the two coefficients in the ratio is an explicit new derivation even though the final simplification runs out of tokens.'),
'P0042':('E','the value of k where this ratio equals 1, which is where the coefficients are maximized','For integer k the maximizing coefficient need not have adjacent ratio equal to 1; in this problem no integer does. The subsequent algebra locates the real-valued crossover correctly.')}
rows=read(p/'B-grades.jsonl')
decisions=[]
for r in rows:
 i=r['blind_id']
 if i in revisions:
  label,quote,reason=revisions[i]
  assert quote in text[i]
  if i not in {v['id'] for v in decisions}:decisions.append(dict(id=i,old_label=r['label'],label=label,quote=quote,reason=reason))
  r.update(label=label,quote=quote,reason=reason)
(p/'B-grades-reviewed.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
(p/'B-review-decisions.json').write_text(json.dumps(decisions,indent=2,ensure_ascii=False))
