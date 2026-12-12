# 现役推理实验结果（`results/`）

本目录是**只追加、不改写**的实验结果归档库。文档和方案从[总实验报告](../docs/总实验报告.md)进入，可复用模块放 [src/](../src/README.md)，评测与部署脚本放 [scripts/](../scripts/README.md)，依赖放 [envs/](../envs/README.md)。

> **Step 初读缓存**：本项目在 Mac 上回收或生成新的指标 JSON 后，按 `AGENTS.md` 运行 `python3 tools/step_review.py <results/.../summary.json> [--protocol <protocol.md>]`，初读结果保存在 `outputs/step-reviews/`。回读历史初读使用 `--cached-only` 或 `python3 tools/step_review.py --latest`。

---

## 已有错误与量化的交互（12 月 12 日事后复核）

[24 题配对分析](../docs/experiment-results/14-错误前缀与量化的交互复核.md) · [指标及复算脚本](2026-12-12-literature-prefix-interaction/) · [原始评分](2026-12-10-dev-controlled-correction/scored_trials.jsonl)

## 自然错步修正与上游残差置换（12 月 12 日完成）

[阶段报告](../docs/experiment-results/13-自然错步修正与上游残差置换.md) · [冻结输入、216 条续写、盲评与复核](2026-12-11-dec18-two-pilots/)

## 完整解题与受控干预（2026 年 12 月 11 日）

| 要查的问题 | 阶段报告 | 直接证据 |
|---|---|---|
| 原评分中的掉点发生在解出前还是解出后？双方答对时，额外思考花在哪里？ | [首次解出与交付](../docs/experiment-results/11-首次解出前后的能力损失与额外思考.md) | [33 条掉点记录](2026-12-11-first-adopted-answer/ledger-A.csv) · [75 对长度分解](2026-12-11-first-adopted-answer/ledger-B.csv) |
| 未解出和慢解出是否遇到同类数学障碍？ | [同题轨迹对读](../docs/experiment-results/12-未解出与慢解出的同题轨迹对读.md) | [51 对逐条引句](2026-12-11-paired-reasoning-obstacles/逐题引句.md) |
| 恢复投影对固定候选、自由首步和实采错项各有什么影响？ | [投影替换与单题干预](../docs/experiment-results/10-Top25投影替换试跑.md) | [静态与自由续写](2026-12-11-v03-phase2b-minloop/full/) · [40 条原标错例](2026-12-11-40-first-error-replay/逐条复核.md) · [P0137 上下游替换](2026-12-11-p0137-input-downstream/metrics.json) |

## V3 Phase 2A 独立复现（2026 年 12 月 11 日）

256 道独立题的首错风险位置和正常位置均出现 W3 候选边际下降，题内差区间跨零。Humming 和 HF eager 观察首错率接近，无可判续写的两端分配使等效区间超出 ±5 个百分点。 [阶段报告](../docs/experiment-results/09-Phase2A-独立复现与后端自由续写.md) · [独立复现协议](../docs/experiment-plans/08-Phase2A独立题复现协议.md) · [运行与盲评结果](2026-12-11-v03-phase2a-independent/)

## V3 Phase 2A 开发回放（2026 年 12 月 10 日）

12 道开发题的正确后继边际在首错位置有 10 道下降、4 道排序翻转。原生 Humming 和反量化 HF eager 在 24 个主候选对上的 W3 排序一致。 [阶段报告](../docs/experiment-results/08-Phase2A-首错边际开发回放.md) · [开发结果和运行日志](2026-12-10-v03-phase2a-dev/)

## Phase 1.5 行为验证（2026 年 12 月 10 日）

| 编号 | 实验报告 | 原始结果 |
|---|---|---|
| Phase 1.5-1 | [同前缀长预算复跑](../docs/experiment-results/04-Phase1.5-1-同前缀长预算复跑.md) | [32,768 token 结果](2026-12-10-v03-phase1-32k/) |
| Phase 1.5-2 | [同错受控纠错](../docs/experiment-results/05-Phase1.5-2-同错受控纠错.md) | [24 题的三条件配对](2026-12-10-dev-controlled-correction/) |
| Phase 1.5-3 | [自然首错盲标](../docs/experiment-results/06-Phase1.5-3-自然首错盲标.md) | [1,024 条轨迹的评分与统计](2026-12-10-dev-natural-first-error/) |
| Phase 1.5-4 | [共同正确前缀单步配对](../docs/experiment-results/07-Phase1.5-4-共同正确前缀单步配对.md) | [独立题的数学复核版](2026-12-10-phase15-shared-step/verified/) |

## Phase 0–1 双种子基线与同前缀续写（2026 年 12 月 9 日至 10 日）

256 题双种子基线与总上下文上限 18,432 token 的同前缀续写为 Phase 1.5 提供配对基线。 [阶段报告](../docs/experiment-results/03-双种子基线与前缀续写.md) · [双种子基线](2026-12-09-v03-phase0/) · [18,432 token 结果](2026-12-09-v03-phase1/len18k/)

## 同前缀闭合探针（2026-12-09）

核心子集已完成 33 题、264 条前缀和 1,584 条续写。40 条暂标可收尾前缀，两模型均自然正确闭合；量化模型在自身的仍需推理前缀上为 92/99，BF16 接手为 99/99。 [实验复核](../docs/experiment-results/02-同前缀闭合探针.md) · [修正版汇总](2026-12-09-paired-close-probe-core-summary-revision/summary.json)

## 量化推理模型长度膨胀与未闭合截断复现（Qwen3-4B / MATH-500 64 题，2026-12-08 至 12-09）

首次 Colab L4（`max_num_seqs=16`）测得 BF16 正确完整交付率 92.19%（59/64）、未闭合截断率 3.13%（2/64）、平均长度 6,251.5 tokens、P95 14,586.9 tokens、173.3 tok/s。 [五组量化基线报告](../docs/experiment-results/01-五组64题量化基线.md)

智星云 A100-SXM4-40GB（`max_num_seqs=32`、`max_tokens=16,384`、seed `174438191`）五组全量对照已完成回收（[full/summary.json](2026-12-08-reasoning-quant-overthinking/a100-20261209/full/summary.json) · [paired_failures.md](2026-12-08-reasoning-quant-overthinking/a100-20261209/full/paired_failures.md) · [4 题冒烟](2026-12-08-reasoning-quant-overthinking/a100-20261209/pilot/summary.json) · [A100 运行日志](2026-12-08-reasoning-quant-overthinking/a100-20261209/staging/) · [A100 运维与收尾记录](../docs/ops/A100.md)）：

| 组别 | 正确完整交付率 | 未闭合截断率 | 重复循环率 | 平均长度 (tok) | P95 长度 (tok) | 相对 BF16 膨胀 | 推理墙钟 (s) | 有效吞吐 (tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bf16` | 93.75% (60/64) | 4.69% (3/64) | 68.75% | 6,141.3 | 15,212.5 | 0.00% | 385.1 | 1,020.7 |
| `w4a16_gptq` | 85.94% (55/64) | 12.50% (8/64) | 75.00% | 7,660.3 | 16,384.0 | +24.73% | 446.8 | 1,097.4 |
| `w4a16_awq` | 90.63% (58/64) | 7.81% (5/64) | 64.06% | 6,614.6 | 16,384.0 | +7.71% | 349.1 | 1,212.7 |
| `w3a16_gptq` | 10.94% (7/64) | 79.69% (51/64) | 92.19% | 15,143.3 | 16,384.0 | +146.58% | 1,205.6 | 803.9 |
| `w3a16_gptq_cot` | 84.38% (54/64) | 12.50% (8/64) | 82.81% | 6,768.9 | 16,384.0 | +10.22% | 375.5 | 1,153.7 |

两次一小时 GPU 订单均关闭自动续费。首次 FlashInfer JIT 采样构建与 CUDA 工具链头文件不兼容，最终五组统一改用 vLLM 通用采样路径。五组逐题结果已回收并校验。A100 与临时 CPU 实例停机后释放了两块保留盘，自定义镜像已退订。详见 [A100 两段租期、镜像迁移、故障恢复与收尾](../docs/ops/A100.md)。

## Qwen2.5-0.5B Apple GPU 推理量化与吞吐（2026-12-01 & 12-06）

WikiText-2 raw 测试集 32 段（上下文 512，15,910 目标词元），按输出通道 INT8 量化在线性前转回 BF16（[blocks.csv](2026-12-01-qwen-w8/blocks.csv) · [summary.json](2026-12-01-qwen-w8/summary.json)）：

| 存为 INT8 的权重 | 投影数 | 困惑度 | 相对 BF16 | 模型参数与缓冲区 |
|---|---:|---:|---:|---:|
| 无（BF16 基线） | 0 | 15.9316 | — | 942.29 MiB |
| 注意力投影 | 96 | 15.9542 | +0.14% | 900.39 MiB |
| MLP 投影 | 72 | 16.0008 | +0.43% | 643.53 MiB |
| 两组投影 | 168 | 16.0195 | +0.55% | 601.62 MiB |

两组同时量化减少参数与缓冲区 340.67 MiB（36.15%）。2026 年 12 月 6 日在同一台 Apple M6（电池、低功耗模式）补测 128 输入 / 64 输出生成吞吐：vLLM-Metal BF16 HTTP 并发 1 / 4 为 102.25 / 283.60 tok/s；Transformers MPS 离线批 1 / 4 下 BF16 为 28.18 / 101.87 tok/s，W8 为 24.53 / 88.70 tok/s（−12.97% / −12.93%）。[测速协议](2026-12-06-qwen-vllm-metal.qfIVJy8p/protocol.md) · [测速汇总](2026-12-06-qwen-vllm-metal.qfIVJy8p/summary.json)

