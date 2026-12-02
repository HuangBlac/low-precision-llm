"""Bound training-process memory by keeping device allocations in a separate process."""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

MiB = 2**20
driver = C.CDLL("libcuda.so.1")


def cuda(call, *args):
    rc = getattr(driver, call)(*args)
    if rc:
        raise RuntimeError(f"{call} returned CUDA error {rc}")


def reserve(mib):
    address = C.c_uint64()
    cuda("cuMemAlloc_v2", C.byref(address), C.c_size_t(mib * MiB))
    cuda("cuMemsetD8_v2", address, C.c_ubyte(0x5A), C.c_size_t(mib * MiB))
    cuda("cuCtxSynchronize")
    return address


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("size", choices=["800M", "1700M"])
    parser.add_argument("backend")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    cuda("cuInit", 0)
    device = C.c_int()
    cuda("cuDeviceGet", C.byref(device), 0)
    context = C.c_void_p()
    cuda("cuDevicePrimaryCtxRetain", C.byref(context), device)
    cuda("cuCtxSetCurrent", context)
    total = C.c_size_t()
    cuda("cuDeviceTotalMem_v2", C.byref(total), device)
    # 800M needs <18,816 MiB and 1.7B needs <39,690 MiB.
    later_cap, extra_mib = (18784, 768) if args.size == "800M" else (39000, 4096)
    hardware_mib = int(subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], text=True).strip())
    # Use device-wide framebuffer capacity for a bound on NVML process usage.
    # Round up one extra MiB so whole-MiB reporting cannot tighten the proof.
    physical_upper = (hardware_mib + 1) * MiB
    permanent_mib = hardware_mib + 1 - later_cap
    permanent = reserve(permanent_mib)
    temporary = reserve(extra_mib)
    cap = physical_upper - permanent_mib * MiB
    record = dict(guard_pid=os.getpid(), cuda_visible_bytes=total.value,
                  nvml_device_total_MiB=hardware_mib, device_upper_bytes=physical_upper,
                  guard_fixed_MiB=permanent_mib, guard_initial_extra_MiB=extra_mib,
                  initial_upper_bytes=cap-extra_mib*MiB, upper_bytes=cap)
    proof = args.output / "guard.json"
    proof.write_text(json.dumps(record, indent=2))
    host, child = socket.socketpair()
    sampler = subprocess.Popen(["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
                                "--format=csv,noheader,nounits", "--loop-ms=100"],
                               stdout=(args.output/"process.csv").open("w"))
    try:
        with (args.output / "training.log").open("w") as log:
            process = subprocess.Popen([sys.executable, "-u", "full_reference.py", args.size,
                                        args.backend, str(args.output/"reference.json")],
                                       env=dict(os.environ, GATE_FD=str(child.fileno())),
                                       pass_fds=(child.fileno(),), stdout=log, stderr=subprocess.STDOUT)
            record["training_pid"] = process.pid
            child.close()
            if host.recv(1) == b"R":
                cuda("cuMemFree_v2", temporary)
                record["all_moments_materialized_before_release"] = True
                host.sendall(b"C")
            record["exit_code"] = process.wait()
    finally:
        sampler.terminate()
        sampler.wait()
        host.close()
        cuda("cuMemFree_v2", permanent)
        proof.write_text(json.dumps(record, indent=2)+"\n")
    sys.exit(record["exit_code"])


if __name__ == "__main__":
    main()
