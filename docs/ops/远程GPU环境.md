# 远程 GPU 与 Python 环境

智星云的现役连接与回收入口见 [A100 运维手册](A100.md#codex-的统一智星云入口)。租前环境准备和离线恢复见[跨项目 GPU 环境工具](../../tools/GPU环境管理.md)。下方的 `/root/eco` 命令对应 2026 年 12 月 1 日的历史部署。

以下命令从这台 Mac 的项目根目录执行。硬件检查使用远端 `nvidia-smi`，Python 检查读取指定解释器里的 PyTorch 版本、CUDA 构建版本和设备可见性。[检查脚本](../../tools/gpu-status)

| 平台 | SSH 入口 | Python 环境与验证记录 |
|---|---|---|
| 智星云 A100 | 本机短名 `eco-a100`，记录于 12 月 1 日该次租期 | 2026-12-01 18:38（北京时间）通过 SSH 实测 Ubuntu 24.04.3、A100-SXM4-40GB、Python 3.12.3、PyTorch 2.14.1+cu130、NumPy 2.5.5。解释器为 `/root/eco/.venv/bin/python`。[环境锁文件](../../results/2026-12-01-eco-a100-40g/uv.lock) |
| Google Colab L4 | 按 `colab sessions` 返回的本机会话名连接 | 2026-12-01 查询时服务端无活动会话。上次 nanoGPT 实测为 NVIDIA L4、PyTorch 2.14.1+cu130，FP8 训练配方使用 torchao 0.10.0。新会话按实测版本登记。[训练配方](../../nanoGPT/README.md) · [设备记录](../../nanoGPT/results/l4-full-768/device.csv) |
| 矩池云 | 已登记本机公钥，尚无已验证的实例入口 | 平台分配实例后，使用当期 SSH 用户、主机、端口和本机身份文件 `~/.ssh/matpool_eco_ed25519` 登录，再运行同一套探针。 |

## 检查已有机器（第 03、10、11 课）

```bash
cd ~/Desktop/low-precision-llm
tools/gpu-status eco-a100 --project /root/eco
ssh eco-a100
```

第一条探针列出远端工作目录、磁盘余量、系统内存、各卡显存与利用率、GPU 进程，以及该项目的 Python 包版本。指定 `--project` 会严格使用该目录的 `.venv/bin/python`，省略时检查远端命令行的 `python3`。出现缺失目录、SSH 失败或所选 PyTorch 看不到 CUDA 时，命令返回非零退出码。

查看 A100 上某个 GPU 进程已经运行了多久，可以把探针列出的 PID 带入 `ps`。SSH 短名的主机、端口与连接复用设置保存在本机 `~/.ssh/config`。该次租期内通过短名复用了已有认证连接。再次租机使用平台当期凭据。实例更换时，先在平台确认新地址和主机指纹，再更新短名。

```bash
ssh eco-a100 'nvidia-smi'
ssh eco-a100 'df -h /root/eco'
```

Colab 先列出会话，再把下例的 `NAME` 换成本项目的实际会话名。探针使用 CLI 的远端命令模式，缺少会话时直接返回。需要明确申请新 L4 时，沿用本机的 `~/.local/bin/colab-connect --gpu L4` 入口。

```bash
~/.local/bin/colab sessions
tools/gpu-status --colab NAME
~/.local/bin/colab ssh -s NAME -i ~/.config/colab-cli/ssh/colab_ed25519 -- 'df -h /content'
```

## 核对原 A100 环境（第 01、06 课）

A100 项目的 uv 位于 `/root/eco-tools/bin/uv`。在 Mac 上执行下列命令，会在服务器离线比对已安装的依赖与项目锁文件，退出码为 0 表示一致。2026-12-01 已实测核对通过，远端 `pyproject.toml`、`uv.lock` 的 SHA-256 也分别与本地归档一致。

```bash
ssh eco-a100 'cd /root/eco && /root/eco-tools/bin/uv sync --check --locked --offline --python .venv/bin/python'
```

## 智星云首次开机复盘

12 月 1 日租用的 A100 按 1 小时计费。从远端创建项目目录到第一次 800M 参数更新用了 **29 分 06 秒至 29 分 25 秒**。首步日志没有逐行时间戳，区间由训练日志的创建时间和两步更新结束时结果文件的创建时间夹定。下表用北京时间，文件时间取自远端文件系统。[原始时间与日志摘录](../../archive/deploy/logs/智星云首次启动记录.txt) · [首步训练记录](../../results/2026-12-01-eco-a100-40g/records/800M.log)

| 时间 | 实际发生的事 |
|---|---|
| 17:54:26–17:54:27 | 创建工作目录，已编码的 C4 训练文件开始落盘。 |
| 17:55:35–17:59:52 | 开始下载 PyTorch，同期准备编译所需的 Python 开发头文件。 |
| 18:09:26 | 生成依赖锁文件，安装包还在下载。 |
| 18:23:08 | 下载日志记录最后一个 cuSPARSE 安装包就绪，此前有多次超时重试。 |
| 18:23:09–18:23:17 | uv 准备 30 个包用时 3.79 秒，安装用时 0.98 秒。随后 PyTorch 探针写出 A100 和 CUDA 版本。 |
| 18:23:32–18:23:51 | 第一组 800M 训练完成前两步，记录了损失和梯度范数。 |

这次最值得提前做的是备齐约 3 GB 的依赖、编译工具链、训练脚本和数据。智星云支持开机前经 SFTP 把文件上传到同区域云盘，再从实例取回。已有宿主或系统镜像里预载了实验环境时，开机后就能验卡、校验输入、运行脚本。若只预存了 Docker 归档，还要计入云盘取回和 `docker load` 的时间。首次 CUDA 编译和首步更新也需要实机时间。29 分钟是本次观察到的准备窗口，实际节省时间有待下次同口径计时。[智星云盘说明](https://gpu.ai-galaxy.cn/datasets/) · [平台镜像与磁盘选项](https://gpu.ai-galaxy.cn/docs_v2/)

## 租卡前构建，租卡后直接运行（第 07 课 Docker 与第 06 课 uv）

A100 显存实验使用 `eco-a100`，nanoGPT 的 L4 FP8 训练使用 `nanogpt-l4`。二者锁定 Linux x86_64、CPython 3.12.3、uv 0.13.10 和全部 Python 依赖。L4 的 PyTorch 与 torchao 版本来自训练记录；Python 补丁版本和未留档的辅助包按本次配方固定。Dockerfile 另以 SHA-256 固定 Python 基础镜像与 uv 镜像，完整基础镜像包含 C/C++ 编译器和 Python 头文件。[Dockerfile](../../envs/Dockerfile) · [A100 依赖](../../envs/eco-a100/pyproject.toml) · [L4 依赖](../../envs/nanogpt-l4/pyproject.toml)

在一台有 Docker 的 CPU 机器上提前构建。在项目根目录运行下例，切换 `profile` 即可准备另一套环境。把导出的镜像与镜像 ID 提前放进平台持久盘，或用这份环境制作平台支持的私有镜像。镜像已缓存的机器可以直接按 ID 启动。

```bash
set -eo pipefail
profile=eco-a100
docker build --platform linux/amd64 --build-arg PROFILE="$profile" -t "low-precision/$profile:locked" envs
docker image inspect --format '{{.Id}}' "low-precision/$profile:locked" > "$profile.image-id"
docker save "low-precision/$profile:locked" | gzip -1 > "$profile.tar.gz"
sha256sum "$profile.tar.gz" > "$profile.tar.gz.sha256"
```

这台 Mac 的 CPU 构建机叫 `lp-images`，用 Lima 启动 Docker。下面的构建命令直接读取已校验的本地安装包，宿主机架构为 Apple Silicon，输出平台为 Linux AMD64。两套镜像共用 PyTorch/CUDA 层，L4 在其上补装 torchao 和绘图依赖。

```bash
lima="$HOME/.local/share/low-precision-llm/lima-2.3.0/bin/limactl"
"$lima" start --tty=false lp-images
"$lima" shell --workdir "$PWD/envs" lp-images -- docker build --platform linux/amd64 \
  --build-context "locked-wheels=$HOME/.local/share/low-precision-llm/wheels" \
  --build-arg WHEEL_SOURCE=locked-wheels --build-arg PROFILE=eco-a100 \
  -t low-precision/eco-a100:locked .
"$lima" stop lp-images
```

在已配置 NVIDIA 容器运行时的 GPU 主机上，第一次从持久盘导入镜像，随后用保存的 ID 验卡。宿主机负责 NVIDIA 驱动，镜像提供 PyTorch 与 CUDA 用户态依赖。[NVIDIA 容器运行说明](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/sample-workload.html)

```bash
docker load -i eco-a100.tar.gz
image_id=$(cat eco-a100.image-id)
docker run --rm --pull=never --gpus all "$image_id" python -c \
  'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
```

本机准备好的 A100 输入包位于 `~/.local/share/low-precision-llm/releases/eco-a100-20261201/eco-a100-inputs.tar.gz`。包中含原训练和验证数组、可运行脚本以及逐文件 SHA-256。显存预留脚本采用归档里的最终修订。把输入包和同名 `.sha256` 文件一并放进持久盘后，从该目录运行下例。每次使用新目录保存结果；显存采样需要容器内训练 PID 与宿主机的 `nvidia-smi` 记录对应，因此这项实验使用宿主 PID 命名空间。[原始输入清单](../../results/2026-12-01-eco-a100-40g/records/inputs.sha256) · [扩展实验修订](../../results/2026-12-01-eco-a100-40g/extended/guard-revision.sha256)

```bash
set -e
sha256sum -c eco-a100-inputs.tar.gz.sha256
run_dir=$(mktemp -d "$PWD/a100-run.XXXXXXXX")
tar -xzf eco-a100-inputs.tar.gz -C "$run_dir"
(cd "$run_dir" && sha256sum -c SHA256SUMS)
docker run --rm --pull=never --gpus all --pid=host \
  -v "$run_dir:/workspace" -w /workspace "$(cat eco-a100.image-id)" bash run.sh
```

发布目录自带[一键启动脚本](../../archive/deploy/eco/start-a100)。例如将整套文件放入 `/mnt/eco-a100`，并将已有的 `/mnt/runs` 用作结果父目录后，以下一条命令会按 ID 复用已加载的镜像；首次使用会先核对归档并导入。验卡与输入校验通过后，脚本立即执行这次实验的七档基线筛查。

```bash
/mnt/eco-a100/start-a100 /mnt/eco-a100 /mnt/runs
```

### 已有 SSH 机器或 Colab，直接用 uv

这次智星云云主机原先没有 Docker 服务。下次若继续选这种系统，可以直接用 uv 的离线包。租卡前在 Mac 用 Python 3.11 或更高版本预下载锁文件内的 wheel 并校验 SHA-256，两套配置共用同一个包目录。将 `envs/` 和 wheel 目录提前放进同区域云盘或持久盘。宿主机需要 Python 3.12.3、C/C++ 编译器、Python 开发头文件和 NVIDIA 驱动。这条路径已在原 A100 的独立空环境重建过，能导入 PyTorch 并识别 CUDA 设备。

```bash
# Mac
python3.12 envs/fetch-wheels.py envs/eco-a100 ~/.local/share/low-precision-llm/wheels
python3.12 envs/fetch-wheels.py envs/nanogpt-l4 ~/.local/share/low-precision-llm/wheels
```

```bash
# Linux，在复制的项目目录中执行。已有 uv 0.13.10 时可直接使用它。
python3.12 -m venv .uv-bootstrap
.uv-bootstrap/bin/python -m pip install --no-index --find-links /mnt/wheels uv==0.13.10
export PATH="$PWD/.uv-bootstrap/bin:$PATH"
WHEELHOUSE=/mnt/wheels envs/sync envs/eco-a100
envs/eco-a100/.venv/bin/python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'
```

有网络时可以直接运行 `envs/sync envs/eco-a100`。L4 把目录换成 `envs/nanogpt-l4`，进入 nanoGPT 仓库后用该环境的绝对解释器路径执行原来的训练命令。在线安装、离线安装和 Docker 构建共用同一锁文件，每次同步后执行 `uv sync --locked --check --offline` 检查已安装依赖。[环境安装入口](../../envs/sync) · [L4 训练命令](../../nanoGPT/README.md)
