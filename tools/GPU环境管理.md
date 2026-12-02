# 在租 GPU 前准备项目环境

这台 Mac 的 `~/.local/bin/gpu-env` 可在任意项目目录运行。环境和任务分开交付，多个训练、推理、评测或数据处理任务可以共用同一个环境。环境包存入 `~/.local/share/gpu-env/releases/`，可用 `GPU_ENV_STORE` 指向共享盘。显式路径（如 `./release-v1`）也可以用作发布目录。

## 开机前

先用 `gpu-env list` 查可复用的发布包。需要新环境时选一个未使用的发布名，按依赖来源使用下面三种打包方式之一。

```bash
# 项目需要固定系统库、CUDA 用户态库、编译器，或要使用自定义安装步骤
gpu-env pack vision-v1 --dockerfile ./Dockerfile --context .

# 已有在本机验证过的镜像，或其他构建机导出的 Docker save 归档
gpu-env pack audio-v1 --image my-audio:tested
gpu-env pack simulation-v1 --archive ./simulation.tar.gz

# 目标机器没有 Docker，从项目的 uv 锁文件生成 Linux 离线包
gpu-env pack inference-v1 --uv ./python-env
```

在 CPU 机器上可让 Docker 关闭网络，用项目自己的最小示例验收镜像里的程序和依赖。需要在启动时读取模型或分词器时，把对应文件也加入验收。例如下面检查已安装的图像处理库。涉及 GPU 算子的部分留到目标机的 `check` 验证。

```bash
gpu-env check vision-v1 --gpus none --offline -- python -c 'from PIL import Image; print(Image.__version__)'
```

Docker 默认生成 Linux AMD64 环境，其他架构可传 `--platform`。项目的 Dockerfile 决定 Python、框架和系统库。希望以后从源码也能重建同一批软件时，应在 Dockerfile 中固定基础镜像摘要并使用项目锁文件。发布包保存已构建的镜像及内容摘要，远端复用同一份产物。

uv 配方目录需要 `.python-version`、`pyproject.toml`、`uv.lock`。`.python-version` 指定精确的 CPython 补丁版本，`pyproject.toml` 用 `[tool.uv]` 下的 `required-version = "==X.Y.Z"` 固定 uv。准备端读取项目版本，下载匹配的 Linux CPython（含 Python.h）、uv 和已锁定的运行时 wheel，核对 SHA-256，并在租前检查离线可安装性。原生包包含默认运行依赖。项目本身以工作目录提供。作业依赖可选插件或开发工具时，可以把所需包列入这份环境配方的运行依赖。需要安装项目自身、从源码编译或添加系统库时，可通过项目的 Dockerfile 完成。原生 uv 环境面向 Linux x86_64、glibc 2.28 或更新版本，系统编译器、驱动和系统动态库由目标机器提供。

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
```

从 Mac 远程调用时，沿用已有 SSH 或 Colab 连接，在远端执行上述命令。预热和检查本身不分配云端实例。第一次在新平台运行时，可分别记录环境就绪和项目首次有效输出的时间，以衡量下一次能省下多少租期。
