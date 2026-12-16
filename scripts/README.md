# 现役可执行脚本（`scripts/`）

本目录存放低精度推理评测与远端部署脚本。历史 ECO / 40M 归档部署脚本位于 [archive/deploy/](../archive/README.md)。

## 评测与校验（`scripts/eval/`）

- [缩放因子实验](../docs/experiment-plans/14b-W3-success-vs-teacher.md)已结束。原 [run_scale_aime.sh](../archive/experiments/scale-aime-initial/run_scale_aime.sh) 会依次运行三个同对照输入组，不能复现实际改过队列的首轮。实际训练使用 [成功轨迹筛选](eval/scale_success.py)、[教师位置抽样](eval/scale_teacher.py) 与 [训练器](eval/train_w3_scale.py)。[部署脚本](deploy/scale_expanded.sh) 依赖已预热的远端固定路径和既有双种子输入。已保存结果用[只读复算方法](../results/README.md)核对，勿直接在归档目录运行写入式命令。
- [C2 标签与组批](eval/scale_c2.py)使用真实题面解析选项字母。输入为校准目录、原分词器 tokenizer.json 和新输出目录。只生成批次和摘要，训练分支位于训练器中。该方案暂停。[原生 AIME 评测](eval/run_aime_baseline.py)按模型和种子保存全题集，一个种子完成前不能据进度条统计成绩。
- 本机测试使用项目虚拟环境，运行 `.venv/bin/python -m unittest discover -s tests`。还原模型和验证 SHA-256 见[结果索引](../results/README.md)。

## 共享模块与部署

- [W3 解包函数](eval/phase2b_prefix_kl.py)仍被缩放因子训练器导入。[五配方入口](eval/run_vllm_overthinking.py)与[结果校验](eval/verify_a100_run.py)供环境验证及旧基线复现使用。
- [智星云恢复](deploy/restore_galaxy.sh) · [校验与下载](deploy/galaxy_cloud_cache.py) · [A100 手册](../docs/ops/A100.md) · [Colab 环境](deploy/setup_colab.sh) · [部署工具](../tools/GPU环境管理.md)。
- [旧推理实验、测试与启动脚本](../archive/inference-2026-12-15/README.md)统一从归档目录进入。早期训练实验见[历史总索引](../archive/README.md)。
