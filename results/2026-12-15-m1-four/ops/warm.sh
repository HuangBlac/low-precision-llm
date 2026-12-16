#!/bin/bash
set -eo pipefail
cd /root/w4
date -Is
nvidia-smi --query-gpu=name,memory.total,memory.free,uuid,driver_version --format=csv
df -h .; free -h
for e in infer quant; do
  p=$PWD/reasoning-$e-v1
  "$p/gpu-env" warm "$p"
  "$p/gpu-env" check "$p" -- python -c 'import torch;assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(8,0) and torch.cuda.is_bf16_supported(including_emulation=False);m=torch.eye(16,device="cuda",dtype=torch.bfloat16);assert (m@m)[0,0]==1;print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(),torch.cuda.mem_get_info())'
  "$p/gpu-env" python "$p" > "$e.path"
  "$(tail -1 "$e.path")" -c 'import sys;print(sys.executable)'
done
date -Is
touch warm.done
