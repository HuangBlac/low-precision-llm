"""Run the same 640-step reference on the whole card; acknowledge initialized moments."""
import os
from pathlib import Path
import socket
import subprocess
import sys

out = Path("unconstrained-800M")
out.mkdir(exist_ok=False)
host, child = socket.socketpair()
with (out/"training.log").open("w") as log, (out/"process.csv").open("w") as samples:
    mon = subprocess.Popen(["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
                            "--format=csv,noheader,nounits", "--loop-ms=100"], stdout=samples)
    try:
        proc = subprocess.Popen([sys.executable, "-u", "full_reference.py", "800M", "native",
                                 str(out/"reference.json")], pass_fds=(child.fileno(),),
                                env=dict(os.environ, GATE_FD=str(child.fileno())), stdout=log,
                                stderr=subprocess.STDOUT)
        child.close()
        if host.recv(1) == b"R":
            host.sendall(b"C")
        sys.exit(proc.wait())
    finally:
        mon.terminate()
        mon.wait()
        host.close()
