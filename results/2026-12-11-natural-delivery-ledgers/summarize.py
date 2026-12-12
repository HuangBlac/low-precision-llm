from pathlib import Path
import csv,json,collections as c
out=Path(__file__).resolve().parent
phase=out.parent/'2026-12-09-v03-phase0'
evidence=out.parent/'2026-12-10-dev-natural-first-error/first-error-evidence.csv'
lab={(r['problem_id'],int(r['seed']),r['model']):r for r in csv.DictReader(evidence.open())}
def load(p):
    return {r['problem_id']:{k:r[k] for k in ('correct_complete','think_closed','finish_reason','thinking_tokens','intermediate_correct_but_failed','post_think_truncation','unclosed_truncation')} for r in map(json.loads,p.open())}
rows=[]
for folder,seed in [('full',135725581),('seed2',174438191)]:
    b,w=[load(phase/folder/('predictions_'+m+'.jsonl')) for m in ('bf16','w3a16_gptq_cot')]
    assert b.keys()==w.keys() and len(b)==256
    for pid in b:
        x,y=b[pid],w[pid]; l=lab[pid,seed,'w3a16_gptq_cot']; bl=lab[pid,seed,'bf16']
        assert int(l['n_thinking_tokens'])==y['thinking_tokens'] and int(bl['n_thinking_tokens'])==x['thinking_tokens']
        e=int(l['error_end']) if l['error_end'] else None
        rows.append(dict(pid=pid,seed=seed,b=x['correct_complete'],w=y['correct_complete'],extra=y['thinking_tokens']-x['thinking_tokens'],outcome='unclosed' if y['unclosed_truncation'] else 'post_close_truncated' if y['post_think_truncation'] else 'closed_incorrect' if not y['correct_complete'] and y['think_closed'] else 'other',match=y['intermediate_correct_but_failed'],status=l['status'],repair=l['recovery'],early=e is not None and e<=4096))
A=[r for r in rows if r['b'] and not r['w']];both=[r for r in rows if r['b'] and r['w']]
def counts(rs,key):return dict(c.Counter(r[key] for r in rs))
def desc(rs):return dict(n=len(rs),unique=len({r['pid'] for r in rs}),by_seed=counts(rs,'seed'),status=counts(rs,'status'),recovery=counts(rs,'repair'),early_recovery=counts([r for r in rs if r['early']],'repair'))
s=dict(unit='paired question and seed, 256 questions x 2 seeds; delta=W3 minus BF16 thinking_tokens; thresholds descriptive',A={**desc(A),'finish':counts(A,'outcome'),'literal_gold_match':counts(A,'match')},reverse=sum(r['w'] and not r['b'] for r in rows),both=desc(both),B={str(t):desc([r for r in both if r['extra']>=t]) for t in [1,1024,2048]},both_total_extra=sum(r['extra'] for r in both))
(out/'summary.json').write_text(json.dumps(s,indent=2));print(json.dumps(s,indent=1))
