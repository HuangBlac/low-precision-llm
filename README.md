# 低精度语言模型实验

## 当前研究

当前研究关注验证损失相当、工具可用时的任务表现。2026 年 12 月 4 日，已在财报两行取数任务上完成校准、新财报行序复核与第二训练种子复验：第一种子在两行年份反序上的行序差距（120/296 对 87/296）未在第二种子上复现（141/296 对 148/296），当前证据支持短训轨迹依赖。2026 年 12 月 7 日经严格评审收束，下一步候选方向转向固定 `Qwen2.5-7B-Instruct` 检查点，在单卡 L4 上用局部 `W16A4KV16`（无旋转 vs. 固定随机 Hadamard）做 400–500 题 FinQA 否证实验与等范数残差回放，待用户确认立项与解除暂停。[研究问题与证据](human.md) · [两行取数校准与配对](results/2026-12-04-finqa-calibrated-7z9ogu8y/README.md) · [第二种子复验](results/2026-12-04-finqa-seed2-nuvyra4g/README.md)

2026 年 12 月 3 日，40M 架构完成两档合成传记配对。两档末点模拟 NVFP4 的同分布验证损失均仅高约 0.24%。在 1、2、4、8 次曝光档，BF16 的终点召回优势由 3,159 万词元档的 5.79 个百分点缩至 6,318 万档的 0.88 个百分点。两档的停曝校准均未通过。人物数随训练预算加倍，主评测的 1,800 名人物与六项属性保持一致。L4 实测 8 微批快于 2、1 微批。[较低预算与微批测速](results/2026-12-03-synthetic-40m-HCNXih/README.md) · [较高预算](results/2026-12-03-synthetic-40m-2p2-oTY6xW/README.md) · [配对曲线](results/2026-12-03-synthetic-40m-2p2-oTY6xW/both-budgets.png)

2026 年 12 月 3 日，**40M 架构的 FineWeb-Edu 长程配对已中断，该设置尚无终点结果。** 凌晨合盖睡眠后，本机监控多次失联并尝试释放 L4；中断发生在首份实例外备份之前。训练数据与配置已保留。第 16 步到第 17 步的双 L4 跨实例恢复验收已通过，Drive 与 Mac 均有完整断点，长跑等待新的决定。[中断时间线](results/2026-12-03-facts40-resume-IRgAFb/incident.md) · [短验收记录](results/2026-12-03-facts40-resume-IRgAFb/README.md) · [原运行协议](results/2026-12-02-rare-facts-40m-a80HPM/protocol.md)

此前，在 L4 上完成 13M 模型、每组 3,355 万词元的 C4 自然背景配对。末三个检查点 NVFP4 的自然验证损失相对 BF16 高 1.97%、2.11%、2.26%；BF16 全部校准事实的延迟翻转率也超过事前门槛。低曝光档 BF16 和模拟 NVFP4 分别答对 30/512、22/512，差距不足以判定曝光代价。本轮止于图 1。[自然语料实测与验收](results/2026-12-02-rare-facts-c4-bY6Emp/README.md) · [中文研究草稿](ChineseScratch.md)

此前在本机 MPS 上完成 40M 架构的合成短跑，各组仅处理 84,672 个目标词元，延迟答对数为 BF16 28/96、模拟 NVFP4 39/96。该轮评估的是留出合成句式，两轮的损失口径和训练规模各自独立。[本机流程核验](results/2026-12-02-fp4-facts-paired-Oh8k9e/README.md)

## 已有实验与资源

- **训练队列暂停。** 此前的权重写回试跑已有部分记录：134M 的一个种子完成七组、各 32 步，271M 的参考组记录到第 5 步。[早期验证协议](results/2026-12-02-early-validation/protocol.md) · [各分支记录](results/2026-12-02-early-validation/runs/)
- **预实验资源。** 优先使用免费 V100 卡时，国内平台现金预算合计上限为 500 元。12 月 1 日卡包记录剩余 5 小时，每单最多抵 2 小时，月底到期。
- **其他方向。** 40 项候选保留为文献筛查记录。比较训练效率时按同等质量所需的时间、显存、数据和能耗评价。[候选清单](docs/研究候选清单.md) · [二轮排序](docs/低精度开放选题与二轮排序.md)
- **已结束的路线。** 单纯更换 FP8 主权重、固定步数回退 BF16、已测布局微调、秩与精度联合调度及 Engram 式查表筛查已归档。Engram 的 5.49 倍指相同表存储容纳的行数。[低精度候选归档](docs/归档/2026-12-01-低精度研究候选.md) · [Engram 归档](docs/归档/2026-12-02-Engram查表写回.md)

## 获取代码与结果

本仓库保存研究草稿、实验代码、环境配置和轻量结果。字符级实验位于独立私有子模块；有两个仓库读取权限时可一并克隆。

```bash
git clone --recurse-submodules https://github.com/HuangBlac/low-precision-llm.git
```

大型模型检查点、原始训练数据包和本机虚拟环境另存。各次实验的 README、曲线、指标及已有校验清单见相应的 `results/` 目录；恢复权重时需另行取得归档中指定的文件。

## C4 训练与检查点复核

| 记录 | 已经测到什么 |
|---|---|
| 单卡基线与显存构成 | L4 的 200M、430M 档中，目标投影主权重和两个 AdamW 矩占全程峰值至多 41.03%、45.92%。在有显存上限的 A100 运行中，1.7B 档完成 640 步，占比为 50.88%–55.78%。把主权重改存 FP8 的 4.845 GiB 是张量毛节省量。[原方案与逐档核算](docs/主权重与优化器状态的单卡验证方案.md) · [A100 原始区间](results/2026-12-01-eco-a100-40g/extended_summary.json) |
| 430M 的三种写回方式 | V100 上 sakiko 三组均完成 640 步。相对 FP32 主权重，直接 FP8 写回和 ECO 反馈的末段验证损失差分别为 −0.00119、−0.00017 nat/token。该种子未达到原定的直接写回退化门槛。Mac 与 L4 的进度按各自归档读取。[V100 配对与单步重放](results/2026-12-01-eco-v100-sakiko/README.md) · [Mac 停止位置](results/2026-12-01-eco-mac-430m-191241/README.md) · [L4 筛查记录](results/2026-12-01-eco-l4-430m-pair/README.md) |
| 第 640 步的逐词元复核 | 在 131,072 个相同 C4 前缀上，用 FP16 评测直接写回组与基线。平均损失差为 −0.00230 nat/token，逐词元差的绝对值均值为 0.17257，首选词元有 16.09% 不同。这个读数衡量两个检查点的预测差别。[逐词元汇总](results/2026-12-02-v100-writeback-readout-pdqfDy/fp16/summary.json) · [写回与解码差异](results/2026-12-02-v100-writeback-readout-pdqfDy/replay.json) |

论文和公开实现见[相关论文](docs/相关论文.md)。复跑所需环境见[跨项目 GPU 工具](tools/GPU环境管理.md)和[本项目远程 GPU 环境](docs/远程GPU环境.md)。

## nanoGPT 训练

宽度 768 的字符级 GPT 在 Tiny Shakespeare 上以固定精度训练 2,000 步。FP8 稳态每步省时 9.21%，计入冷启动和验证后全程省时 3.09%。在后续三种子实验中，第 750 步从同一个 FP8 检查点改用 BF16，0/3 个种子达到预设追回条件。唯一分叉前差距超过 0.001 的种子，其验证损失差由 +0.00189 扩大到 +0.00429。按预设门槛，该方向停在单卡。[三种子曲线](nanoGPT/results/l4-recovery-768-01/recovery.png) · [训练配置与结果](nanoGPT/README.md)

另外，在宽度 128 的同一个 CPU 检查点上，模拟投影权重梯度乘法的 FP8 操作数舍入，训练 32 步后只替换 AdamW 的二阶矩。两条分支随后均用 BF16 舍入的操作数继续训练，乘法使用 FP32。4 种批次顺序下，第 64 步的平均验证损失差为 −0.00000372（替换减保留）。这项诊断单独衡量优化器状态对后续更新的影响。[诊断实现](results/2026-12-01-adam-shadow/probe.py) · [配对结果](results/2026-12-01-adam-shadow/continuation.csv)

## Qwen 推理

Qwen2.5-0.5B Base 在 Apple GPU 上评估 WikiText-2 raw 测试集的 32 段文本，上下文 512，共 15,910 个目标词元。投影权重按输出通道量化为 INT8，在线性运算前转回 BF16。注意力投影指 Q、K、V 和输出投影，注意力分数与激活沿用原精度。[量化实现](evaluate_w8.py) · [四组评测入口](results/2026-12-01-qwen-w8/compare_groups.py)

| 存为 INT8 的权重 | 投影数 | 困惑度 | 相对 BF16 | 模型参数与缓冲区 |
|---|---:|---:|---:|---:|
| 无（BF16 基线） | 0 | 15.9316 | — | 942.29 MiB |
| 注意力投影 | 96 | 15.9542 | +0.14% | 900.39 MiB |
| MLP 投影 | 72 | 16.0008 | +0.43% | 643.53 MiB |
| 两组投影 | 168 | 16.0195 | +0.55% | 601.62 MiB |

两组同时量化后，模型参数与缓冲区少占 340.67 MiB（36.15%）。2026 年 12 月 6 日在同一台 Apple M6（电池、低功耗模式）补测了 128 输入 / 64 输出生成吞吐：vLLM-Metal BF16 HTTP 并发 1 / 4 分别为 102.25 / 283.60 tok/s；Transformers MPS 离线批 1 / 4 下 BF16 为 28.18 / 101.87 tok/s，W8 为 24.53 / 88.70 tok/s（W8 相对降 12.97% / 12.93%；两套路径提示独立采样，仅作描述对比）。运行峰值显存待测。[逐段损失](results/2026-12-01-qwen-w8/blocks.csv) · [环境与汇总](results/2026-12-01-qwen-w8/summary.json) · [生成测速协议](results/2026-12-06-qwen-vllm-metal.qfIVJy8p/protocol.md) · [测速汇总](results/2026-12-06-qwen-vllm-metal.qfIVJy8p/summary.json)

复跑四组时，从本目录使用安装了 PyTorch、transformers、huggingface_hub 和 pyarrow 的推理环境。将模型快照目录和 WikiText-2 测试集 parquet 路径分别传给脚本，把结果写到新目录。项目自带的 `.venv/` 可复核训练数据，推理依赖需单独准备。

```bash
PYTHONPATH=. python results/2026-12-01-qwen-w8/compare_groups.py \
  --model "$MODEL_DIR" --test "$TEST_PARQUET" --output "$(mktemp -d)"
```
