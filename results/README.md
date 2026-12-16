# 现役推理实验结果（`results/`）

本目录是**只追加、不改写**的实验结果归档库。文档和方案从[总实验报告](../docs/总实验报告.md)进入，可复用模块放 [src/](../src/README.md)，评测与部署脚本放 [scripts/](../scripts/README.md)，依赖放 [envs/](../envs/README.md)。

## AIME 原始基线与缩放因子优化（2026 年 12 月 16 日）

| 口径 | 用途与原始证据 |
|---|---|
| 四种子基线 | [报告](../docs/experiment-results/19-AIME2425-BF16-W3基线.md) · [汇总](2026-12-16-aime2425-baseline/summary.json) · [配置](2026-12-16-aime2425-baseline/run_config.json) |
| 双种子偏好试跑、共同首种子比较 | [报告](../docs/experiment-results/20-W3-scale-AIME.md) · [指标](2026-12-16-scale-aime/metrics.json) · [逐题表](2026-12-16-scale-aime/paired.csv) · [偏好](2026-12-16-scale-aime/run01/preference/) · [正例](2026-12-16-scale-aime/run02/positive/) · [教师](2026-12-16-scale-aime/run02/kl/) · [账单](2026-12-16-scale-aime/billing-public.json) |
| 标签与事后复核 | [报告](../docs/experiment-results/21-校准标签和固定前缀复核.md) · [标签](2026-12-16-scale-audits/labels/labels.csv) · [候选批次](2026-12-16-scale-audits/labels/c2_summary.json) · [来源待核的片段汇总](2026-12-16-scale-audits/fixed-prefix/summary.json) |

### 本机只读复核

在项目根目录使用 Python 3.12。下面的复算直接调用统计函数，不改写已归档的 metrics.json。正例组退出码 1 对应第二种子主动中断。首种子预测文件与另两组都应覆盖相同的 60 题。

```bash
for run in results/2026-12-16-{aime2425-baseline,scale-aime,scale-audits}; do
  (cd "$run" && { list=SHA256SUMS; if [ -f SHA256SUMS.public ]; then list=SHA256SUMS.public; fi; shasum -a 256 -c "$list"; }) || exit 1
done
PYTHONPATH=scripts/eval .venv/bin/python - <<'PYTHON'
from compare_scale_expanded import summarize
from pathlib import Path
import json
root = Path("results/2026-12-16-scale-aime")
actual = summarize(root, Path("results/2026-12-16-aime2425-baseline"), True)
assert json.loads(json.dumps(actual)) == json.loads((root / "metrics.json").read_text())
PYTHON
```

### 从原权重还原模型

每个模型保存 scale 补丁和 train.json 中的完整权重哈希。使用 [还原程序](../scripts/eval/restore_scale_model.py)指定原数学 W3、补丁目录和不存在的目标目录。三个可选补丁目录为 run01/preference、run02/positive 和 run02/kl。下例会在临时目录生成约 2 GB 的模型。

```bash
base="$HOME/.local/share/low-precision-llm/releases/reasoning-a100-20261209/checkpoints/w3a16_gptq_cot"
arm=results/2026-12-16-scale-aime/run02/positive
.venv/bin/python scripts/eval/restore_scale_model.py "$base" "$arm" "$(mktemp -d)/model"
```

12 月 16 日两次运行的公开账单已去除实例名。缩放因子实验用 SHA256SUMS.public 校验公开副本，原账单及原清单留在本机。运行快照保留复制前的相对路径。标签子目录中的原校验清单指向生成时的工作目录，归档复核使用外层 SHA256SUMS。云盘备份核验记录见[运维手册](../docs/ops/A100.md)。

## 短分支能否预示最终交付分歧（2026 年 12 月 15 日）

[阶段报告](../archive/inference-2026-12-15/docs/experiment-results/18-ONPTQ-signal.md) · [复核说明](2026-12-15-onptq-signal/README.md) · [汇总](2026-12-15-onptq-signal/run01/metrics.json) · [64 题配对](2026-12-15-onptq-signal/paired.csv) · [256 支原始解答](2026-12-15-onptq-signal/run01/branches.jsonl) · [账单](2026-12-15-onptq-signal/billing.json)

固定数学 W3，比较同一题内的高低分位置。Step 初读可通过 `python3 tools/step_review.py results/2026-12-15-onptq-signal/run01/metrics.json --protocol archive/inference-2026-12-15/docs/experiment-plans/13-ONPTQ-signal.md --cached-only` 查阅。

## 四种配方的完整轨迹评分与解题重测（2026 年 12 月 15 日）

[阶段报告](../archive/inference-2026-12-15/docs/experiment-results/17-M1-four.md) · [汇总与检验](2026-12-15-m1-four/metrics.json) · [16 条参考轨迹](2026-12-15-m1-four/generated.jsonl) · [逐位置 KL](2026-12-15-m1-four/positions.csv.gz) · [64 题配对结果](2026-12-15-m1-four/behavior.csv) · [账单](2026-12-15-m1-four/billing.json)

阅读协议请用文档目录中的原文，运行快照保留了复制前的相对路径。正式评分使用 [W4 方案](../archive/inference-2026-12-15/docs/experiment-plans/12c-M1-W4.md)和 [W3 补充方案](../archive/inference-2026-12-15/docs/experiment-plans/12d-M1-four.md)。[初稿 §5](../archive/inference-2026-12-15/docs/experiment-plans/12-M1-mean-KL.md)列出统计规则。四组均用同一份权重完成各自的评分与解题。[复核说明](2026-12-15-m1-four/README.md)列出四份权重包和逐组 JSONL 的对应关系。两种 W3 记录中以 `w4_` 开头的字段也指该行的被测模型。

### 怎样复核

在仓库根目录用 Python 3.12 和 NumPy 执行。将 `WEIGHTS` 设为四个独立权重 ZIP 所在的目录。每次使用新的临时目录，原始结果保持只读。

```bash
run=results/2026-12-15-m1-four
check_dir=$(mktemp -d)
(cd "$run" && shasum -a 256 -c SHA256SUMS)
python3 "$run/scripts/eval/verify_m1_four.py" "$run" "$run" "${WEIGHTS:?请设置权重包目录}" "$check_dir/metrics.json"
cmp "$run/metrics.json" "$check_dir/metrics.json"
```

[权重清单](2026-12-15-m1-four/WEIGHTS.sha256)对应四份 ZIP。[云端清单](2026-12-15-m1-four/drive-sha256.txt)另含复现包、参考轨迹、逐位置 KL 和汇总文件。回查本次 Step 初读使用 `python3 tools/step_review.py results/2026-12-15-m1-four/metrics.json --protocol archive/inference-2026-12-15/docs/experiment-plans/12d-M1-four.md --cached-only`，缓存保存在本地。

### 早期检查与历史行为

- 12 月 14 日的[尾项检查](../archive/inference-2026-12-15/docs/experiment-results/16-M1-topk.md)覆盖[数学题开头 256 个位置](2026-12-14-m1-topk/positions.jsonl)及[跨模型与文本对照](2026-12-14-topk-comparison/metrics.json)。12 月 13 日的[两题 CPU 检查](../archive/inference-2026-12-15/docs/experiment-results/15-M1-CPU-smoke.md)保留了[参考题清单和校准块](2026-12-13-m1-cpu-smoke/)。
- [12 月 9 日五组行为](2026-12-08-reasoning-quant-overthinking/a100-20261209/full/summary.json)缺原量化权重的可核对哈希，独立于本轮重测。[256 题第一轮](2026-12-09-v03-phase0/full/summary.json)与[第二轮](2026-12-09-v03-phase0/seed2/summary.json)仅比较 BF16 和数学 W3。[前缀末端 KL](2026-12-11-v03-phase2b-diagnostics/kl-summary.json)覆盖特定位置。
- [双种子覆盖率复核](2026-12-13-dev-two-draw-coverage/metrics.json)统计两次至少一次成功，依赖金标。[解释范围](../archive/inference-2026-12-15/docs/literature/校准样本与重复失败.md)。12 月 13 日的该项复核和两题 CPU 检查均未查到本机 Step 初读缓存。

## 已有错误与量化的交互（12 月 12 日事后复核）

[24 题配对分析](../archive/inference-2026-12-15/docs/experiment-results/14-错误前缀与量化的交互复核.md) · [指标及复算脚本](2026-12-12-literature-prefix-interaction/) · [原始评分](2026-12-10-dev-controlled-correction/scored_trials.jsonl)

## 自然错步修正与上游残差置换（12 月 12 日完成）

[阶段报告](../archive/inference-2026-12-15/docs/experiment-results/13-自然错步修正与上游残差置换.md) · [冻结输入、216 条续写、盲评与复核](2026-12-11-dec18-two-pilots/)

## 完整解题与受控干预（2026 年 12 月 11 日）

| 要查的问题 | 阶段报告 | 直接证据 |
|---|---|---|
| 原评分中的掉点发生在解出前还是解出后？双方答对时，额外思考花在哪里？ | [首次解出与交付](../archive/inference-2026-12-15/docs/experiment-results/11-首次解出前后的能力损失与额外思考.md) | [33 条掉点记录](2026-12-11-first-adopted-answer/ledger-A.csv) · [75 对长度分解](2026-12-11-first-adopted-answer/ledger-B.csv) |
| 未解出和慢解出是否遇到同类数学障碍？ | [同题轨迹对读](../archive/inference-2026-12-15/docs/experiment-results/12-未解出与慢解出的同题轨迹对读.md) | [51 对逐条引句](2026-12-11-paired-reasoning-obstacles/逐题引句.md) |
| 恢复投影对固定候选、自由首步和实采错项各有什么影响？ | [投影替换与单题干预](../archive/inference-2026-12-15/docs/experiment-results/10-Top25投影替换试跑.md) | [静态与自由续写](2026-12-11-v03-phase2b-minloop/full/) · [40 条原标错例](2026-12-11-40-first-error-replay/逐条复核.md) · [P0137 上下游替换](2026-12-11-p0137-input-downstream/metrics.json) |

## V3 Phase 2A 独立复现（2026 年 12 月 11 日）

256 道独立题的首错风险位置和正常位置均出现 W3 候选边际下降，题内差区间跨零。Humming 和 HF eager 观察首错率接近，无可判续写的两端分配使等效区间超出 ±5 个百分点。 [阶段报告](../archive/inference-2026-12-15/docs/experiment-results/09-Phase2A-独立复现与后端自由续写.md) · [独立复现协议](../archive/inference-2026-12-15/docs/experiment-plans/08-Phase2A独立题复现协议.md) · [运行与盲评结果](2026-12-11-v03-phase2a-independent/)

## V3 Phase 2A 开发回放（2026 年 12 月 10 日）

12 道开发题的正确后继边际在首错位置有 10 道下降、4 道排序翻转。原生 Humming 和反量化 HF eager 在 24 个主候选对上的 W3 排序一致。 [阶段报告](../archive/inference-2026-12-15/docs/experiment-results/08-Phase2A-首错边际开发回放.md) · [开发结果和运行日志](2026-12-10-v03-phase2a-dev/)

## Phase 1.5 行为验证（2026 年 12 月 10 日）

| 编号 | 实验报告 | 原始结果 |
|---|---|---|
| Phase 1.5-1 | [同前缀长预算复跑](../archive/inference-2026-12-15/docs/experiment-results/04-Phase1.5-1-同前缀长预算复跑.md) | [32,768 token 结果](2026-12-10-v03-phase1-32k/) |
| Phase 1.5-2 | [同错受控纠错](../archive/inference-2026-12-15/docs/experiment-results/05-Phase1.5-2-同错受控纠错.md) | [24 题的三条件配对](2026-12-10-dev-controlled-correction/) |
| Phase 1.5-3 | [自然首错盲标](../archive/inference-2026-12-15/docs/experiment-results/06-Phase1.5-3-自然首错盲标.md) | [1,024 条轨迹的评分与统计](2026-12-10-dev-natural-first-error/) |
| Phase 1.5-4 | [共同正确前缀单步配对](../archive/inference-2026-12-15/docs/experiment-results/07-Phase1.5-4-共同正确前缀单步配对.md) | [独立题的数学复核版](2026-12-10-phase15-shared-step/verified/) |

## Phase 0–1 双种子基线与同前缀续写（2026 年 12 月 9 日至 10 日）

256 题双种子基线与总上下文上限 18,432 token 的同前缀续写为 Phase 1.5 提供配对基线。 [阶段报告](../archive/inference-2026-12-15/docs/experiment-results/03-双种子基线与前缀续写.md) · [双种子基线](2026-12-09-v03-phase0/) · [18,432 token 结果](2026-12-09-v03-phase1/len18k/)

## 同前缀闭合探针（2026-12-09）

核心子集已完成 33 题、264 条前缀和 1,584 条续写。40 条暂标可收尾前缀，两模型均自然正确闭合；量化模型在自身的仍需推理前缀上为 92/99，BF16 接手为 99/99。 [实验复核](../archive/inference-2026-12-15/docs/experiment-results/02-同前缀闭合探针.md) · [修正版汇总](2026-12-09-paired-close-probe-core-summary-revision/summary.json)

## 量化推理模型长度膨胀与未闭合截断复现（Qwen3-4B / MATH-500 64 题，2026-12-08 至 12-09）

首次 Colab L4（`max_num_seqs=16`）测得 BF16 正确完整交付率 92.19%（59/64）、未闭合截断率 3.13%（2/64）、平均长度 6,251.5 tokens、P95 14,586.9 tokens、173.3 tok/s。 [五组量化基线报告](../archive/inference-2026-12-15/docs/experiment-results/01-五组64题量化基线.md)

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

## 历史快照中的旧路径

冻结协议与旧 README 保留生成时的相对路径。下表按目标文件汇总原位无法跳转的链接，不改变原始快照及其校验值。早期推理脚本和专属测试见[归档目录](../archive/inference-2026-12-15/README.md)。

| 来源运行 | 可直接访问的文件 |
|---|---|
| 2026-12-14-m1-topk | [12a-M1-CPU-smoke.md](../archive/inference-2026-12-15/docs/experiment-plans/12a-M1-CPU-smoke.md) |
| 2026-12-15-m1-four | [03-QDA-阅读笔记.md](../docs/literature/03-QDA-阅读笔记.md) |
| 2026-12-15-m1-four | [12c-M1-W4.md](../archive/inference-2026-12-15/docs/experiment-plans/12c-M1-W4.md) |
| 2026-12-15-m1-four | [checkpoint.sha256](2026-12-10-v03-phase2a-dev/checkpoint.sha256) |
| 2026-12-15-m1-four | [12-M1-mean-KL.md](../archive/inference-2026-12-15/docs/experiment-plans/12-M1-mean-KL.md) |
| 2026-12-01-eco-mac-430m-191241 | [eco_mac_pair.py](../archive/experiments/eco_mac_pair.py) |
| 2026-12-11-v03-phase2a-independent | [08-Phase2A-首错边际开发回放.md](../archive/inference-2026-12-15/docs/experiment-results/08-Phase2A-首错边际开发回放.md) |
| 2026-12-10-v03-phase2a-dev、2026-12-11-v03-phase2a-independent | [03-同前缀纠错归因与修复协议-V3.md](../archive/inference-2026-12-15/docs/experiment-plans/03-同前缀纠错归因与修复协议-V3.md) |
| 2026-12-11-dec18-two-pilots | [1218一页研究主张.md](../archive/inference-2026-12-15/docs/1218一页研究主张.md) |
| 2026-12-10-v03-phase2a-dev | [07a-Phase2A开发候选.jsonl](../archive/inference-2026-12-15/docs/experiment-plans/07a-Phase2A开发候选.jsonl) |
| 2026-12-10-v03-phase2a-dev | [07-Phase1.5-4-共同正确前缀单步配对.md](../archive/inference-2026-12-15/docs/experiment-results/07-Phase1.5-4-共同正确前缀单步配对.md) |
| 2026-12-01-eco-l4-430m-pair | [eco_l4_pair.py](../archive/experiments/eco_l4_pair.py) |
| 2026-12-01-eco-l4-430m-pair | [eco_compact.py](../archive/experiments/eco_compact.py) |
| 2026-12-01-eco-l4-430m-pair | [eco_l4_summary.py](../archive/experiments/eco_l4_summary.py) |
| 2026-12-01-eco-l4-430m-pair | [eco_l4_storage.py](../archive/experiments/eco_l4_storage.py) |
| 2026-12-01-eco-l4-430m-pair | [eco_compact_check.py](../archive/experiments/eco_compact_check.py) |
| 2026-12-11-v03-phase2b-minloop | [09-Phase2B最小闭环协议.md](../archive/inference-2026-12-15/docs/experiment-plans/09-Phase2B最小闭环协议.md) |
| 2026-12-01-eco-v100-sakiko | [eco_followup/README.md](../archive/experiments/eco_followup/README.md) |
| 2026-12-15-onptq-signal | [17-M1-four.md](../archive/inference-2026-12-15/docs/experiment-results/17-M1-four.md) |
| 2026-12-16-scale-aime | [19-AIME2425-BF16-W3基线.md](../docs/experiment-results/19-AIME2425-BF16-W3基线.md) |
| 2026-12-16-scale-aime | [m1_cpu_smoke.py](../archive/inference-2026-12-15/scripts/eval/m1_cpu_smoke.py) |
| 2026-12-16-scale-aime | [run_aime_baseline.py](../scripts/eval/run_aime_baseline.py) |
| 2026-12-16-scale-aime | [2026-12-16-aime2425-baseline](2026-12-16-aime2425-baseline) |
| 2026-12-10-dev-controlled-correction | [04a-dev-controlled-prefixes.jsonl](../archive/inference-2026-12-15/docs/experiment-plans/04a-dev-controlled-prefixes.jsonl) |
