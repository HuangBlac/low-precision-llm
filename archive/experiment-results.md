# 已归档实验结果

历史结果保存在原始实验目录。相关方案与脚本见 [归档索引](README.md)。

## 财报取数（FinQA）短训精度对照（2026-12-04）

核心结论：第一种子在两行年份反序上的行序差距（120/296 对 87/296）**未在第二种子上复现**（141/296 对 148/296），当前证据支持短训轨迹依赖。

| 实验 | 核心实测 | 归档入口 |
|---|---|---|
| 第二种子复验 | 第 56 步损失匹配点换行前后全对：第一种子 BF16 120/296 vs. FP4 87/296；第二种子 141/296 vs. 148/296 | [README](../results/2026-12-04-finqa-seed2-nuvyra4g/README.md) · [summary.json](../results/2026-12-04-finqa-seed2-nuvyra4g/summary.json) |
| 新财报行序复核 | 33 份未用财报、两行年份反序：取首行最近年 BF16 67/148 vs. FP4 35/148；取末行 98/148 vs. 120/148 | [README](../results/2026-12-04-finqa-row-order-30cg4qkw/README.md) · [summary.json](../results/2026-12-04-finqa-row-order-30cg4qkw/summary.json) |
| 两行取数校准与配对 | 第 56 步损失匹配：常规问 BF16 84/111 vs. FP4 82/111，变体均为 82/111；共同答对常规问 69 对的变体差 +1.45 pp（95% CI [−5.06, +8.34]） | [README](../results/2026-12-04-finqa-calibrated-7z9ogu8y/README.md) · [summary.json](../results/2026-12-04-finqa-calibrated-7z9ogu8y/summary.json) |
| 简化题（四选一 / 直接选列） | 四选一 BF16 52/222 vs. FP4 54/222（未达门槛）；直接选列第 48 步损失匹配两组常规与变体均为 111/111 | [四选一](../results/2026-12-04-finqa-condition-mps-9f325_3e/README.md) · [直接选列](../results/2026-12-04-finqa-direct-cell-ltd1p7xt/README.md) · [L4/初版](../results/2026-12-04-finqa-condition-l4-4oqqduzf/README.md) · [MPS 初版](../results/2026-12-04-finqa-condition-gvzrah7n/README.md) |

## FP4 低频事实习得与保留（2026-12-02 至 12-03）

| 实验 | 规模与预算 | 核心实测 | 归档入口 |
|---|---|---|---|
| 40M 合成传记配对（低预算） | 28.7M 实参，每组 3,159 万词元 | NVFP4 末点验证损失 +0.24%；等词元/等损失曝光倍数 1.211 / 1.175；1–8 次曝光档终点召回差 +5.79 pp；停曝校准未通过；L4 8 微批快于 2、1 微批 | [README](../results/2026-12-03-synthetic-40m-HCNXih/README.md) · [summary.json](../results/2026-12-03-synthetic-40m-HCNXih/summary.json) |
| 40M 合成传记配对（高预算） | 28.7M 实参，每组 6,318 万词元（人物数加倍） | NVFP4 末点验证损失 +0.24%；等词元/等损失曝光倍数 1.030 / 1.001；1–8 次曝光档终点召回差 +0.88 pp；停曝校准未通过 | [README](../results/2026-12-03-synthetic-40m-2p2-oTY6xW/README.md) · [配对曲线](../results/2026-12-03-synthetic-40m-2p2-oTY6xW/both-budgets.png) |
| 40M FineWeb-Edu 长程与跨实例恢复 | 40M 架构（长程中断，无终点结果） | 凌晨合盖失联致首份备份前中断；第 16→17 步双 L4 跨实例恢复验收已通过 | [中断时间线](../results/2026-12-03-facts40-resume-IRgAFb/incident.md) · [短验收](../results/2026-12-03-facts40-resume-IRgAFb/README.md) · [原协议](../results/2026-12-02-rare-facts-40m-a80HPM/protocol.md) |
| 13M C4 自然背景配对 | L4，每组 3,355 万词元 | 末三检查点 NVFP4 验证损失高 1.97%/2.11%/2.26%；低曝光档答对 BF16 30/512 vs. NVFP4 22/512，止于图 1 | [README](../results/2026-12-02-rare-facts-c4-bY6Emp/README.md) · [summary.json](../results/2026-12-02-rare-facts-c4-bY6Emp/summary.json) |
| 40M 本机 MPS 合成短跑 | 各 84,672 目标词元（流程核验） | 留出合成句式延迟答对：BF16 28/96 vs. NVFP4 39/96 | [配对](../results/2026-12-02-fp4-facts-paired-Oh8k9e/README.md) · [MPS 核验](../results/2026-12-02-fp4-facts-mps-FvzAsi/README.md) · [留出核验](../results/2026-12-02-fp4-facts-holdout-7v258O/README.md) |

## C4 显存构成、ECO 写回与早期筛查（2026-12-01 至 12-02）

| 实验 | 核心实测 | 归档入口 |
|---|---|---|
| 单卡基线与显存构成 | L4 200M/430M 档目标投影主权重 + AdamW 矩占峰值至多 41.03%/45.92%；A100 1.7B 档 640 步占比 50.88%–55.78%（主权重改 FP8 毛节省 4.845 GiB） | [A100 40G](../results/2026-12-01-eco-a100-40g/README.md) · [extended_summary.json](../results/2026-12-01-eco-a100-40g/extended_summary.json) · [L4 筛查](../results/2026-12-01-eco-l4-sweep/capacity.csv) · [L4 门禁](../results/2026-12-01-eco-l4-gate/gate.json) · [430M 门禁](../results/2026-12-01-eco-l4-430m-gate/gate.json) |
| 430M 三种写回方式 | V100 `sakiko` 三组完成 640 步；相对 FP32 主权重，直接 FP8 写回与 ECO 反馈末段损失差 −0.00119、−0.00017 nat/token（未达退化门槛） | [V100 配对](../results/2026-12-01-eco-v100-sakiko/README.md) · [Mac 记录](../results/2026-12-01-eco-mac-430m-191241/README.md) · [L4 筛查](../results/2026-12-01-eco-l4-430m-pair/README.md) |
| 第 640 步逐词元复核 | 131,072 个相同 C4 前缀 FP16 评测：平均损失差 −0.00230 nat/token，逐词元绝对差均值 0.17257，首选词元 16.09% 不同 | [逐词元汇总](../results/2026-12-02-v100-writeback-readout-pdqfDy/fp16/summary.json) · [写回重放](../results/2026-12-02-v100-writeback-readout-pdqfDy/replay.json) |
| 早期写回试跑（已暂停） | 134M 一个种子完成七组、各 32 步；271M 参考组记录到第 5 步 | [协议](../results/2026-12-02-early-validation/protocol.md) · [各分支记录](../results/2026-12-02-early-validation/runs/) |
| Engram 查表写回（CPU） | 相同表存储容纳行数 5.49 倍；方向已归档 | [README](../results/engram-write-cpu-20261202-003713/README.md) · [summary.json](../results/engram-write-cpu-20261202-003713/summary.json) |
| 秩与精度 CPU 审计 | 方向已归档（脚本写入所在目录，复跑须先复制到新子目录） | [loss.csv](../results/rank-precision-cpu-audit-20261201-222337/loss.csv) · [reference-and-timing.json](../results/rank-precision-cpu-audit-20261201-222337/reference-and-timing.json) |
| Adam 二阶矩影子探针 | 宽度 128 CPU 检查点，第 64 步平均验证损失差 −0.00000372（脚本须先复制到新子目录再复跑） | [probe.py](../results/2026-12-01-adam-shadow/probe.py) · [continuation.csv](../results/2026-12-01-adam-shadow/continuation.csv) |

## nanoGPT 字符级训练（独立子模块）

Tiny Shakespeare 宽度 768 训练 2,000 步：FP8 稳态每步省时 9.21%、全程省时 3.09%；后续三种子第 750 步回退 BF16 为 0/3 达标（唯一分叉前差距 > 0.001 的种子由 +0.00189 扩至 +0.00429），停在单卡。[三种子曲线](../nanoGPT/results/l4-recovery-768-01/recovery.png) · [完整报告](../nanoGPT/README.md)
