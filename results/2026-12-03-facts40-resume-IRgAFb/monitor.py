"""A transport failure has no authority to terminate a running VM."""
import time
def wait_for_worker(probe,deadline,report=print,delay=6):
    misses=0
    while time.monotonic()<deadline:
        try:
            status=probe()
        except (OSError,RuntimeError,TimeoutError) as exc:
            misses+=1
            report(f'Observer unavailable ({misses}, {type(exc).__name__}); retaining worker')
            time.sleep(delay)
            continue
        if status=='0':return
        if status!='running':raise RuntimeError(f'Confirmed worker exit {status}')
        time.sleep(delay)
    raise TimeoutError('Explicit budget/time deadline reached')
