"""The decision to run FP4 uses validation only."""
import json
from pathlib import Path

root=Path(__file__).resolve().parent
rows=[json.loads(s) for s in (root/'bf16-predictions.jsonl').read_text().splitlines()]
dev=[r for r in rows if r['split']=='dev' and r['step']==64]
assert len(dev)==104
groups={g:sum(r['correct'] for r in dev if r['cond']==g)/52 for g in ['usual','variant']}
avg=sum(groups.values())/2
gate=avg>=.70 and min(groups.values())>=.65
metrics={'bf16_dev_step':64,'n_reports':34,'n_tables':52,'n_questions':len(dev),
         'accuracy_by_condition':groups,'overall_accuracy':avg,'pass':gate}
(root/'bf_gate.json').write_text(json.dumps(metrics,indent=2)+'\n')
print(metrics)
if not gate:
    audit=json.loads((root/'data-audit.json').read_text())
    held=[r for r in rows if r['split']=='test' and r['step']==64]
    assert len(held)==222
    metrics.update(verdict='stop_after_bf16_validation_gate', seed=174438191, nvfp4_ran=False,
                   heldout_tables=audit['pages']['test'],heldout_reports=audit['report_count']['test'],
                   heldout_endpoint={g:sum(r['correct'] for r in held if r['cond']==g) for g in groups})
    (root/'summary.json').write_text(json.dumps(metrics,indent=2)+'\n')
    raise SystemExit(2)
