# 低精度语言模型实验

本仓库研究低精度推理能否在相同时间内交付更多正确答案。当前比较 Qwen3-4B 的 BF16 与数学轨迹校准的 3 位权重量化模型，结合自然解题轨迹和原生内核计时，追踪正确率、思考长度与端到端效率。

## 现役进展

- **干预试验（2026 年 12 月 12 日）。** 修正自然错步与保留错误的等长改写均正确交付 20/24，逐对结果一致。替换上游残差后，复核发现 3 条首步由错转对、3 条由对转错。[两项试验与评分敏感性](docs/experiment-results/13-自然错步修正与上游残差置换.md)
- **完整解题（2026 年 12 月 11 日）。** 已核对哪些题未能正确交付、哪些题仍答对却花了更多思考 token，并回到同题同种子的原文比较模型卡住的位置。当前问题是模型能否用题设条件排除错误解释，以及能否把已得出的正确中间结果用于下一步。[总实验报告](docs/总实验报告.md) · [投稿里程碑](docs/NeurIPS2027投稿里程碑.md)
- **Apple GPU 权重量化与吞吐基线（Qwen2.5-0.5B）**：已完成 WikiText-2 INT8 权重量化困惑度/显存对照与 vLLM-Metal / Transformers MPS 吞吐评测，代码见 [src/qwen_w8/](src/README.md)，结果见 [results/README.md](results/README.md)。

## 目录导航

| 目录 | 入口 | 职责 |
|---|---|---|
| `docs/` | [实验文档索引](docs/README.md) | 编号实验方案与结果、运维手册、参考文献及阅读笔记 |
| `src/` | [src/README.md](src/README.md) | 可复用的现役 Python 模块（`src/qwen_w8/`；根目录 `evaluate_w8.py` 仅作兼容转发） |
| `scripts/` | [scripts/README.md](scripts/README.md) | 现役可执行脚本：评测与校验（`scripts/eval/`）、远端部署与启动（`scripts/deploy/`） |
| `results/` | [results/README.md](results/README.md) | 现役推理结果索引与原始指标 |
| `envs/` | [envs/README.md](envs/README.md) | 各卡架构与任务的纯依赖锁文件注册表（`Dockerfile`、`uv.lock`、`fetch-wheels.py`、`sync`） |
| `tools/` | [tools/GPU环境管理.md](tools/GPU环境管理.md) | 跨项目离线打包 `gpu-env`、一键同步/验卡/跑任意脚本 `gpu-launch`、探针 `gpu-status` 与 `step_review.py` |
| 智星云运维 | [A100 运维手册](docs/ops/A100.md#codex-的统一智星云入口) | 通过 `aiGalaxyCompute` 查询实例、验证 SSH 和校验回收产物，使用 `gpu-launch` 部署和执行 |
| `archive/` | [archive/README.md](archive/README.md) | 已暂停课题的只读归档（文档、实验代码、部署脚本与日志） |

## 获取代码与结果

本仓库保存研究文档、实验代码、环境配方与轻量结果；大型检查点、原始数据包和本机虚拟环境另存。拥有两个仓库读取权限时，一并克隆子模块：

```bash
git clone --recurse-submodules https://github.com/HuangBlac/low-precision-llm.git
```
