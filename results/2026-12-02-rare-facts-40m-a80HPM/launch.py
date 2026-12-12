"""Finalize a benchmark-selected paired budget, stage validated inputs and supervise."""
from pathlib import Path
import os,subprocess as sp,time,json,sys
p=Path(__file__).resolve().parent;card=sys.argv[1];name='facts40m-'+card
def shell(args,log):
    with (p/log).open('a') as f:sp.run(args,cwd=p,stdout=f,stderr=sp.STDOUT,check=True)
worker_handed_off=False
try:
    while not (p/'mixed-manifest.json').exists():
        if (p/'prepare-mix.log').exists() and 'Traceback (most recent call last)' in (p/'prepare-mix.log').read_text():raise RuntimeError('mix generation failed')
        time.sleep(8)
    if json.loads((p/'selected-config.json').read_text()) != json.loads((p/'config.json').read_text()):
        (p/'config.json').write_bytes((p/'selected-config.json').read_bytes())
        shell(['uv','run','--no-project','--with','tokenizers','--with','numpy','python','-Bu','mix.py'],'prepare-selected.log')
        shell(['uv','run','--no-project','--with','tokenizers','--with','numpy','python','-Bu','verify_inputs.py'],'verify-selected.log')
    # Exclude partial chunks from an earlier length if resuming staging.
    expected=json.loads((p/'mixed-manifest.json').read_text())['mix_sha256']
    cache=p/'corpus'/'parts'
    if cache.exists() and (not (cache/'stream').exists() or (cache/'stream').read_text()!=expected):
        import shutil
        shutil.rmtree(cache)
    cache.mkdir(exist_ok=True);(cache/'stream').write_text(expected)
    shell([sys.executable,'-Bu','stage.py',name],'stage.log')
    worker_handed_off=True
    shell([sys.executable,'-Bu','supervise.py',name],'controller.log')
    shell([sys.executable,'-Bu','summarize.py'],'summary.log')
    # Step reads the final metrics on the Mac after the paired run has finished.
    review_script = p.parents[1] / 'tools' / 'step_review.py'
    with (p / 'step-review.log').open('a') as review_log:
        try:
            review = sp.run([sys.executable, str(review_script), str(p / 'summary.json'),
                             '--protocol', str(p / 'protocol.md')], stdout=sp.PIPE, text=True,
                            stderr=sp.STDOUT, timeout=370)
            message = review.stdout
            if review.returncode:
                message += '\nStep 5 review pending; retry tools/step_review.py on summary.json'
            print(message, file=review_log, flush=True)
            print(message, flush=True)
        except (OSError, sp.TimeoutExpired) as exc:
            print('Step 5 review pending:', exc, file=review_log)
            print('Step 5 review pending:', exc, flush=True)
    shell([sys.executable,'-Bu','plot.py',str(p)],'plot.log')
except BaseException:
    if not worker_handed_off and not (p/'released').exists():
        sp.run([str(Path.home()/'.local/bin/colab'),'stop','-s',name],cwd=p,timeout=90)
    raise
