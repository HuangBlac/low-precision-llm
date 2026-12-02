# 单张 A100 上的投影权重与 AdamW 状态

实验使用智星云的 NVIDIA A100-SXM4-40GB，单次租用 1 小时，订单 ¥2.75。训练数据与 L4 基线逐字节相同。每次更新从 C4 顺序读取 8 个微批，每批 512 个词元，配对种子为 174438191。量化后的操作数解码为 BF16 再做矩阵乘法。[硬件记录](remote-probe.txt) · [数据与脚本哈希](records/inputs.sha256)

1.7B 档的目标张量为 19,845 MiB。有显存上限的完整 640 步运行中，进程显存峰值在 35,578–39,000 MiB 之间，因此占比在 **50.88%–55.78%** 之间。第 384、512、640 步的主验证损失均值为 6.30235 nat/token。800M 档在独占整卡的 21 步测量中，占比上界为 51.54%；带上限的运行在第 2 步反向传播时耗尽可用显存。随后独占整卡跑完 609 次更新和 4 次验证，按租期截止停止。进程采样峰值同为 18,254 MiB，第 512 步确定性 E4M3 验证损失为 6.15887 nat/token。[整卡训练日志](unconstrained-800M/training.log)30M 至 430M 的五个小档位均可由短测排除。[显存区间](extended_summary.json) · [限额试跑日志](extended/800M-full/training.log) · [七档筛查](short_summary.json)

## 用 uv 复现

锁文件面向 Linux x86_64 和 Python 3.12。A100 实测使用 uv 0.13.10、PyTorch 2.14.1+cu130、NumPy 2.5.5，环境位于项目的 `.venv`。在新的 Linux 工作目录中复制本目录的 `*.py`、`*.sh`、`pyproject.toml`、`uv.lock`，并放入同批次的 [train.npy](../2026-12-01-eco-l4-gate/train.npy) 和 [validation.npy](../2026-12-01-eco-l4-gate/validation.npy)。宿主机需要兼容的 NVIDIA 驱动、可用的 C 工具链和 Python 开发头文件。[锁文件](uv.lock) · [远端环境验证](torch-probe.txt) · [依赖检查](uv-sync.log)

```bash
uv sync --locked --python 3.12
uv run --frozen python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name())'
uv run --frozen bash run.sh
uv run --frozen bash extended.sh
OMP_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=1 uv run --frozen python unconstrained.py
```

`run.sh` 写入新的 `records/`，执行七档基线筛查。`extended.sh` 写入新的 `extended/`，执行两档连续更新、验证及带显存上限的长程基线。首次 21 步试跑在验证时触发 PyTorch 图编译变体数上限。重跑把允许的变体数从默认值提高到 64，保持模型、数据、舍入和更新相同。首次失败与成功重跑的原始日志均已归档。[七档筛查](short_summary.json) · [重跑入口](retry_steady.py)

## 如何核对显存占比

分子只含 Transformer 块内投影层的 FP32 主权重和两个 AdamW 矩，按底层存储地址去重。每隔 100 ms 获取一次逐进程显存，筛选训练进程 PID，并与 PyTorch 分配器记录的峰值取较大者。这样得到分母的下界，可据此排除不满足条件的档位。独占整卡的常规测量只给出占比上界。

另一次运行让独立进程预先分配、写满并持续持有已知字节数的显存。整卡帧缓冲容量向上放宽 1 MiB，扣除该进程持有的字节数，即为训练进程用量的硬上界。首个更新完成后，训练进程核对目标张量全部就位，再允许独立进程释放一部分显存。若后续观测到的进程用量已超过初期的硬上界，就能确定全程峰值发生在两个矩均已常驻的阶段。上下界对应这次有显存上限的运行。验证每 128 步评测固定 256 段 C4 文本，每段 512 个目标词元，分别用确定性 E4M3 操作数和 BF16 操作数。[显存预留与握手](capacity_guard.py) · [基线与验证](full_reference.py) · [复算程序](verify_extended.py)
