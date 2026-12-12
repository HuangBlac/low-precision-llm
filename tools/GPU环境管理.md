# 跨项目 GPU 环境管理与一键调度

这台 Mac 的 `~/.local/bin/gpu-env`、`~/.local/bin/gpu-status` 与 `~/.local/bin/gpu-launch`（仓库源码位于 `tools/`）可在任意项目目录运行。**环境、代码与数据彻底解耦**：租机前在本机一次性打好离线环境包，开机后无论换什么脚本、换什么显卡（L4 / A100 / 4090 / H100 / V100），一条 `gpu-launch` 命令即可完成代码同步、离线预热、硬件算力自检并进入正式计算。环境包存入 `~/.local/share/gpu-env/releases/`，可用 `GPU_ENV_STORE` 指向共享盘。

## 开机前

智星云实例状态、租赁、SSH 验证和结果回收走 [A100 运维手册的 MCP 入口](../docs/ops/A100.md#codex-的统一智星云入口)。本页的 `gpu-launch` 示例使用已核验的 SSH 别名。

先用 `gpu-env list` 查可复用的发布包（输出包含后端类型与目标平台 / `glibc` 下限）。需要新环境时选一个未使用的发布名，按依赖来源使用下面三种打包方式之一。

```bash
# 项目需要固定系统库、CUDA 用户态库、编译器，或要使用自定义安装步骤
gpu-env pack vision-v1 --dockerfile ./Dockerfile --context .

# 已有在本机验证过的镜像，或其他构建机导出的 Docker save 归档
gpu-env pack audio-v1 --image my-audio:tested
gpu-env pack simulation-v1 --archive ./simulation.tar.gz

# 目标机器没有 Docker，从项目的 uv 锁文件生成 Linux 离线包（自动识别 wheel 所需的最低 glibc 下限，如 2.28 或 2.31）
gpu-env pack reasoning-infer-v1 --uv envs/reasoning-overthinking-infer
gpu-env pack reasoning-quant-v1 --uv envs/reasoning-overthinking-quant
```

在 CPU 机器上可让 Docker 关闭网络，用项目自己的最小示例验收镜像里的程序和依赖。需要在启动时读取模型或分词器时，把对应文件也加入验收。例如下面检查已安装的图像处理库。涉及 GPU 算子的部分留到目标机的 `check` 验证。

```bash
gpu-env check vision-v1 --gpus none --offline -- python -c 'from PIL import Image; print(Image.__version__)'
```

Docker 默认生成 Linux AMD64 环境，其他架构可传 `--platform`。项目的 Dockerfile 决定 Python、框架和系统库。希望以后从源码也能重建同一批软件时，应在 Dockerfile 中固定基础镜像摘要并使用项目锁文件。发布包保存已构建的镜像及内容摘要，远端复用同一份产物。

uv 配方目录需要 `.python-version`、`pyproject.toml`、`uv.lock`。`.python-version` 指定精确的 CPython 补丁版本，`pyproject.toml` 用 `[tool.uv]` 下的 `required-version = "==X.Y.Z"` 固定 uv。`gpu-env pack --uv` 会自动扫描锁文件中 Linux `x86_64` wheel 的最低 `manylinux` 版本（默认 `2.28`，当依赖包含如 `llguidance` 等高版本 wheel 时自动提升至 `2.31` / `2.34`，也可通过 `--glibc 2.35` 或 `[tool.gpu-env] min-glibc = "2.35"` 显式指定），下载匹配的便携式 Linux CPython（含 `Python.h`）、uv 和全部运行时 wheel，核对 SHA-256 并在租前离线干跑校验。所有发布包与全局 wheel 缓存（`~/.cache/gpu-env/wheels`）硬链接去重，多套 PyTorch/CUDA 环境在本地仅占一份公共磁盘空间。

将**环境发布目录**提前放到 GPU 所在区域可访问的持久盘或云盘。将**项目代码、权重和数据**单独预置并按项目自己的提交号、版本或哈希固定。换命令、数据或检查点时可以直接复用之前的环境。若目标只能在租机后导入镜像或复制文件，这部分耗时仍计入租期。智星云支持先通过 SFTP 上传到同区域云盘，再创建 GPU 服务器。[智星云使用说明](https://gpu.ai-galaxy.cn/datasets/)

## 在目标机器上

已有 SSH 机器可以先从 Mac 执行 `gpu-status 主机短名 --hardware-only`，检查驱动、显存、GPU 进程、内存和磁盘。已有 Colab 会话用 `gpu-status --colab 会话名 --hardware-only`。这两种检查都可在机器刚交付、项目 Python 环境尚待恢复时执行。

每份发布包自带运行器。在已放好环境的目录运行下例，用 `--` 分隔管理选项与项目自己的命令。`--workdir` 指向执行机器上实际存在的项目目录，输出写入该目录或项目指定的存储。在 Mac 上用 Lima 做 CPU 验收时，绑定的目录需要已共享给 Linux 虚拟机。单独检查镜像中已安装的程序可直接用 `check`。

```bash
cd /mnt/environments/vision-v1
./gpu-env warm .
./gpu-env check .
./gpu-env run . --workdir /mnt/projects/vision \
  --mount /mnt/datasets:/data:ro -- python train.py --data /data/train
```

`warm` 在冷启动时校验并导入镜像或离线创建虚拟环境。再次使用同一版本时复用本机缓存。Docker 按镜像 ID 运行，uv 按环境清单摘要隔离解释器与安装包。uv 任务可以直接使用宿主的持久盘路径，`--mount` 用于 Docker。原生 uv 缓存默认在 `~/.cache/gpu-env/`，可用 `XDG_CACHE_HOME` 放到持久盘上。同一环境下可执行其他项目或其他框架的命令，例如：

```bash
./gpu-env run . --workdir /mnt/projects/evaluation -- python score.py
./gpu-env run . --gpus none --workdir /mnt/projects/data -- bash prepare-data.sh
```

`check` 默认查看可见的 NVIDIA GPU。也可提供项目自己的小型验收命令，验证实际框架能使用 GPU。没有系统 Python 3.9 或更高版本的 uv 目标机可用包内的 `./gpu-env-bootstrap` 代替 `./gpu-env`。Docker 路线需要 Docker Engine 和兼容的 GPU 容器运行时。宿主机的内核、驱动、显卡架构和首次现场编译影响实际运行。

```bash
./gpu-env check . -- python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'
./gpu-env python .   # 恢复原生 uv 环境并直接输出其解释器绝对路径（供跨环境子进程调用）
```

## 从 Mac 一键同步、验卡并运行任意脚本（`gpu-launch`）

日常实验无需手写 `rsync`、环境变量导出或 `quant_python=$(...)` 胶水命令，直接从 Mac 调用 `gpu-launch`（同时支持普通 SSH 主机与 `--colab` 会话）：

```bash
# 首次上机（或 CPU 预部署盘加 --gpus none）：同步双环境 + 代码 + 模型资产，校检 SM>=8.0 与原生 BF16，并跑冒烟测试
gpu-launch eco-a100 \
  --env infer=reasoning-infer-v1 --env quant=reasoning-quant-v1 \
  --sync-envs --sync-code \
  --sync-assets ~/.local/share/low-precision-llm/releases/reasoning-a100-20261209/assets \
  --min-sm 80 --require-bf16 --offline \
  -- python scripts/eval/run_vllm_overthinking.py \
     --model @ASSETS/Qwen3-4B --dataset-file @ASSETS/data/math500.jsonl \
     --calibration-file @ASSETS/data/wikitext.parquet --skip-cot-calibration --smoke --groups bf16,w3a16_gptq \
     --output-dir @ROOT/runs/pilot

# 后续换脚本或改参数：复用已缓存环境，跑完自动拉回结果目录
gpu-launch eco-a100 \
  --env infer=reasoning-infer-v1 --env quant=reasoning-quant-v1 \
  --sync-code --min-sm 80 --require-bf16 --offline \
  --pull runs/exp1:results/2026-12-09-exp1 \
  -- python scripts/eval/run_vllm_overthinking.py \
     --model @ASSETS/Qwen3-4B --dataset-file @ASSETS/data/math500.jsonl \
     --cot-dataset-file @ASSETS/data/math-lighteval-train.parquet --calibration-file @ASSETS/data/wikitext.parquet --num-problems 64 \
     --output-dir @ROOT/runs/exp1
```

`gpu-launch` 会自动：
1. **双通道传输**：远端有 `rsync` 时走 `rsync -aH` 保留硬链接，无 `rsync`（如 Colab 或精简容器）自动回退流式 `tar`；远端已存在发布包时自动跳过重传；
2. **多环境协同注入**：按 `--env alias=release` 自动预热全部环境，导出 `GPU_ENV_<ALIAS>_PYTHON`（如 `quant` 自动同时导出 `OVERTHINKING_QUANT_PYTHON`），并支持在命令行中使用 `@ROOT`、`@ASSETS`、`@QUANT_PYTHON` 占位符；
3. **跨卡硬件门禁与自适应**：执行前校验系统 `glibc`、GPU 算力 `--min-sm`、原生 BF16 矩阵乘，并根据实测显存自动注入 `GPU_MAX_SEQS`（`>=38 GB` 为 `32`，`>=20 GB` 为 `16`，其余 `8`），同时按阶段输出 `transfer_s`、`env_ready_s`、`job_exec_s` 计时。
