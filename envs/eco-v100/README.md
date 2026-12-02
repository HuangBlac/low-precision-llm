# ECO 的 V100 环境

uv 配方固定 Linux x86_64 上的 CPython 3.12.3、NumPy 2.2.6 和 PyTorch 2.7.1+cu118。官方 PyTorch 轮子的 `libtorch_python.so` 包含 `sm_70` 编译标志。CUDA 11.8 的对应 Linux 驱动从 520.61.05 起，满足 CUDA 11.x 小版本兼容条件的较早驱动可用实卡探针验证。[PyTorch 官方轮子](https://download.pytorch.org/whl/cu118/torch/) · [CUDA 11.8 驱动版本](https://docs.nvidia.com/cuda/archive/11.8.0/cuda-toolkit-release-notes/)

## 打包与校验

本机已打包 `eco-v100-uv-20261201`，用 `~/.local/bin/gpu-env list` 查找并复用。依赖变化时在项目根目录用新发布名打包，再将发布目录和代码预置到目标机器可访问的位置。[GPU 环境管理](../../tools/GPU环境管理.md)

```bash
~/.local/bin/gpu-env pack "${NEW_V100_RELEASE:?请指定未使用的发布名}" --uv envs/eco-v100
```

在 Linux x86_64 上从项目根目录运行下列命令。其中 `ECO_V100_RELEASE` 指向已部署的发布目录。

```bash
"$ECO_V100_RELEASE/gpu-env" warm "$ECO_V100_RELEASE"
"$ECO_V100_RELEASE/gpu-env" check "$ECO_V100_RELEASE" --gpus none -- \
  python "$PWD/envs/eco-v100/check.py" --cpu
"$ECO_V100_RELEASE/gpu-env" check "$ECO_V100_RELEASE" -- \
  python "$PWD/envs/eco-v100/check.py"
```

实卡探针要求 V100，检查 E4M3FN 编解码、RMSNorm、FP16 autocast、因果 SDPA 前反向和融合 AdamW 单步更新。

## 智星云预装镜像

2026 年 12 月 1 日，智星云 Tesla V100-SXM2-32GB 已通过下述探针。实机为 Python 3.12.7、PyTorch 2.5.0+cu124、NumPy 2.1.3，三个分支在同卡小模型上均已验证断点恢复。[硬件与软件](../../results/2026-12-01-eco-v100-sakiko/records/software.json) · [恢复核验](../../results/2026-12-01-eco-v100-sakiko/records/restore-check.json)

选择 `ubuntu22_cuda12.4` 后，在预装 Python 3.12 环境中运行同一个探针。`--image` 会检查 PyTorch 2.5 系列、PyTorch 的 CUDA 12.4 构建和 SM70，并在实卡上执行同一套算子。

```bash
python envs/eco-v100/check.py --image
```

## 已有官方运行镜像

已有 Docker 和 NVIDIA Container Toolkit 的机器可以复用下列 Linux AMD64 镜像，并运行同一份实卡探针。镜像内的 Python 和 NumPy 版本由探针输出。配对实验的各分支需共用一份环境。[PyTorch 官方镜像](https://hub.docker.com/layers/pytorch/pytorch/2.7.1-cuda11.8-cudnn9-runtime/images/sha256-8d409f72f99e5968b5c4c9396a21f4b723982cfdf2c1a5b9cc045c5d0a7345a1)

```bash
image=pytorch/pytorch:2.7.1-cuda11.8-cudnn9-runtime@sha256:8d409f72f99e5968b5c4c9396a21f4b723982cfdf2c1a5b9cc045c5d0a7345a1
docker run --rm --gpus all --network none --mount "type=bind,src=$PWD,dst=/work,readonly" \
  "$image" python /work/envs/eco-v100/check.py
```
