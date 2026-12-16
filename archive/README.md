# 已暂停课题归档（`archive/`）

[当前项目状态](../docs/PROGRESS.md) · [当前实验结果](../results/README.md)

历史材料按研究问题整理，原始证据保留在对应运行目录。旧稿中的“当前”和“下一步”均指成稿当日。只读查阅，重新运行须另建输出目录。

## 量化推理与旧队列

- [2026 年 12 月 8–15 日推理实验](inference-2026-12-15/README.md)收录闭合与纠错、首错和局部干预、四配方 KL、短分支、专属测试和部署脚本。
- [12 月 16 日最初的三组启动脚本](experiments/scale-aime-initial/run_scale_aime.sh)保留当时的同题配对设计。实际只执行到偏好组，后两组改用[调整方案](../docs/experiment-plans/14b-W3-success-vs-teacher.md)。不直接执行旧队列。
- [应用与训练侧结果总账](experiment-results.md)包括 FinQA、FP4 低频事实、ECO 写回、Engram 和秩与精度等历史研究。ECO 的 [A100 入口](deploy/eco/start-a100)已放回对应部署目录。

## 归档文档（`archive/docs/`）

- **前序主线收束**：[active-finqa-2026-12-07.md](docs/active-finqa-2026-12-07.md)（2026-12-07 FinQA `W16A4KV16` 否证 Pilot 方向收束与 40M/FinQA 总结）
- **论文草稿（`docs/drafts/`）**：[ChineseScratch.md](docs/drafts/ChineseScratch.md)
- **历史方案（`docs/proposals/`）**：
  - [FP4低频知识预实验记录与备选对照.md](docs/proposals/FP4低频知识预实验记录与备选对照.md)
  - [主权重与优化器状态的单卡验证方案.md](docs/proposals/主权重与优化器状态的单卡验证方案.md)
  - [低精度开放选题与二轮排序.md](docs/proposals/低精度开放选题与二轮排序.md)
  - [研究候选清单.md](docs/proposals/研究候选清单.md)
  - [秩与精度联合预训练计划.md](docs/proposals/秩与精度联合预训练计划.md)
- **已清洗讨论稿（`docs/discussions/`）**：
  - [2026-12-04-低精度归因/讨论稿.md](docs/discussions/2026-12-04-低精度归因/讨论稿.md)（原文对照见 `发言与原句.json`）
- **已关闭方向（`docs/closed/`）**：
  - [2026-12-01-低精度研究候选.md](docs/closed/2026-12-01-低精度研究候选.md)
  - [2026-12-02-Engram查表写回.md](docs/closed/2026-12-02-Engram查表写回.md)
  - [2026-12-03-FP4低频事实旧稿.md](docs/closed/2026-12-03-FP4低频事实旧稿.md)

## 归档实验代码（`archive/experiments/`）

- **ECO 显存与写回**：`eco_*.py`、`eco_v100/`、[eco_followup/README.md](experiments/eco_followup/README.md)
- **FP4 低频事实（40M / 13M）**：`rare_facts/`（`run.py`、`precision.py`、`summarize.py`、`build_paraphrase_probes.py`、`step_birth_city_templates.json`）

## 归档部署脚本与日志（`archive/deploy/`）

- **ECO 远端脚本（`deploy/eco/`）**：`eco_l4_batch.sh`、`run_eco_l4_pair.sh`、`run_eco_sweep.sh`、`run_v100.sh`
- **历史启动日志（`deploy/logs/`）**：[智星云首次启动记录.txt](deploy/logs/智星云首次启动记录.txt)
