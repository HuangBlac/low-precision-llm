"""Replay the old supervisor's eight failed SSH polls against the corrected entry."""
from pathlib import Path
import tempfile,runpy,sys,shutil,subprocess,time,tarfile,io,json
from unittest.mock import patch
root=Path(__file__).resolve().parent
script=root.parent/'2026-12-02-rare-facts-40m-a80HPM'/'supervise.py'
report=[]
for disappears in (False,True):
    with tempfile.TemporaryDirectory() as tmp:
        t=Path(tmp);(t/'corpus').mkdir();shutil.copy(script,t)
        calls=[];counts={'poll':0}
        def fake(args,**kw):
            op=args[1];calls.append(op)
            if op=='ssh' and 'cat output/progress.json' in args[-1]:
                counts['poll']+=1
                if counts['poll']<=8:raise subprocess.CalledProcessError(255,['ssh'])
                if counts['poll']==9:return '{"step":17}'
                return 'EXIT=0'
            if op=='sessions':
                return '[facts40m-l4] active' if not disappears else '[colab] No active sessions found on server.'
            if op=='download':
                with tarfile.open(args[-1],'w:gz') as tar:
                    item=tarfile.TarInfo('output/complete');item.size=2;tar.addfile(item,io.BytesIO(b'17'))
            if op=='stop':assert counts['poll']==10 and not disappears
            return ''
        with patch.object(subprocess,'check_output',fake),patch.object(time,'sleep',lambda _:None),patch.object(sys,'argv',[str(t/script.name),'facts40m-l4']):
            try:runpy.run_path(str(t/script.name),run_name='__main__')
            except RuntimeError:
                if not disappears:raise
        assert calls.count('stop')==int(not disappears)
        report.append(dict(server_absent=disappears,failed_polls=8,stop_calls=calls.count('stop'),stop_calls_while_observer_disconnected=0,normal_release_after_confirmed_exit=not disappears,confirmed_exit_poll=None if disappears else 10,polls=counts['poll']))
(root/'observer-check.json').write_text(json.dumps(report,indent=2))
