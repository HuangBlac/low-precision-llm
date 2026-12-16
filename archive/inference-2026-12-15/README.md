# 量化推理早期实验归档

2026 年 12 月 8–15 日 · [现役进度](../../docs/PROGRESS.md) · [原始结果与复算](../../results/README.md) · [其他历史课题](../README.md)

本目录保留原来的相对结构和实验编号。阶段报告记录当时的判断，复现以对应运行的协议和脚本快照为准。停止的方向不会自动排入新作业。

| 问题 | 留下的主要证据 |
|---|---|
| 吞吐、生成长度与终止 | 量化后吞吐提高，输出变长时每分钟正确完成题数仍可能下降。同前缀延长预算能恢复部分交付。 |
| 首错与纠错 | 共同正确前缀上首个新推断更易出错。同错控制没有证实纠错劣势被额外放大。 |
| 权重归因与修复 | 投影替换改变候选分数，未改善自由首步。等长改写与直接修正错步的交付结果相同。 |
| 配方选择与短分支 | 四配方排序中 W4 胜负未定。四步分歧未达到启动加权校准的条件。 |

[一页主张](docs/1218一页研究主张.md) · [原版 PDF](docs/1218一页研究主张.pdf) · [重新抽取校准样本的讨论](docs/literature/校准样本与重复失败.md) · [短分支加权讨论稿](docs/短分支加权GPTQ.md) · [文献原件与阅读笔记](../../docs/literature/README.md)

## 复现入口

在仓库根目录执行以下命令。历史脚本按当时的目录布局解析相对路径，进入本目录后再使用旧文档中以 scripts 或 tests 开头的命令。结果链接仅供读取，禁止将历史输出路径用作新作业目录。运行快照若保留旧版相对链接，请从下方对应报告定位原文件。归档中的部署脚本按当时的机器和目录配置保存，未在新租期重新上线验证。

```bash
.venv/bin/python -m unittest discover -s tests
(cd archive/inference-2026-12-15 && ../../.venv/bin/python -m unittest discover -s tests)
```

共享的解包、五配方评测及校验函数通过相对链接复用。根目录的原始结果没有搬动。旧目录保留少量跳转页供冻结记录引用。旧局部 scale 修复草案与当前分组缩放因子训练器分开维护。

## 阶段报告

- [01-五组64题量化基线](docs/experiment-results/01-五组64题量化基线.md)
- [02-同前缀闭合探针](docs/experiment-results/02-同前缀闭合探针.md)
- [02a-七条失败前缀续写对齐](docs/experiment-results/02a-七条失败前缀续写对齐.md)
- [03-双种子基线与前缀续写](docs/experiment-results/03-双种子基线与前缀续写.md)
- [04-Phase1.5-1-同前缀长预算复跑](docs/experiment-results/04-Phase1.5-1-同前缀长预算复跑.md)
- [05-Phase1.5-2-同错受控纠错](docs/experiment-results/05-Phase1.5-2-同错受控纠错.md)
- [06-Phase1.5-3-自然首错盲标](docs/experiment-results/06-Phase1.5-3-自然首错盲标.md)
- [07-Phase1.5-4-共同正确前缀单步配对](docs/experiment-results/07-Phase1.5-4-共同正确前缀单步配对.md)
- [08-Phase2A-首错边际开发回放](docs/experiment-results/08-Phase2A-首错边际开发回放.md)
- [09-Phase2A-独立复现与后端自由续写](docs/experiment-results/09-Phase2A-独立复现与后端自由续写.md)
- [10-Top25投影替换试跑](docs/experiment-results/10-Top25投影替换试跑.md)
- [11-首次解出前后的能力损失与额外思考](docs/experiment-results/11-首次解出前后的能力损失与额外思考.md)
- [12-未解出与慢解出的同题轨迹对读](docs/experiment-results/12-未解出与慢解出的同题轨迹对读.md)
- [13-自然错步修正与上游残差置换](docs/experiment-results/13-自然错步修正与上游残差置换.md)
- [14-错误前缀与量化的交互复核](docs/experiment-results/14-错误前缀与量化的交互复核.md)
- [15-M1-CPU-smoke](docs/experiment-results/15-M1-CPU-smoke.md)
- [16-M1-topk](docs/experiment-results/16-M1-topk.md)
- [17-M1-four](docs/experiment-results/17-M1-four.md)
- [18-ONPTQ-signal](docs/experiment-results/18-ONPTQ-signal.md)

## 协议与输入

- [02-同前缀闭合探针协议-V2](docs/experiment-plans/02-同前缀闭合探针协议-V2.md)
- [03-同前缀纠错归因与修复协议-V3](docs/experiment-plans/03-同前缀纠错归因与修复协议-V3.md)
- [03a-研究假设与验证顺序](docs/experiment-plans/03a-研究假设与验证顺序.md)
- [03b-V3设计推演](docs/experiment-plans/03b-V3设计推演.md)
- [03c-探索性前缀回放清单.jsonl](docs/experiment-plans/03c-探索性前缀回放清单.jsonl)
- [03d-早期错步与同错纠正的辨别设计](docs/experiment-plans/03d-早期错步与同错纠正的辨别设计.md)
- [04-dev受控纠错-冻结协议](docs/experiment-plans/04-dev受控纠错-冻结协议.md)
- [04a-dev-controlled-prefixes.jsonl](docs/experiment-plans/04a-dev-controlled-prefixes.jsonl)
- [05-dev自然轨迹首错-冻结协议](docs/experiment-plans/05-dev自然轨迹首错-冻结协议.md)
- [06-Phase1.5共同正确前缀单步协议](docs/experiment-plans/06-Phase1.5共同正确前缀单步协议.md)
- [06a-dev13-shared-prefixes.jsonl](docs/experiment-plans/06a-dev13-shared-prefixes.jsonl)
- [07-Phase2A开发回放协议](docs/experiment-plans/07-Phase2A开发回放协议.md)
- [07a-Phase2A开发候选.jsonl](docs/experiment-plans/07a-Phase2A开发候选.jsonl)
- [08-Phase2A独立题复现协议](docs/experiment-plans/08-Phase2A独立题复现协议.md)
- [09-Phase2B最小闭环协议](docs/experiment-plans/09-Phase2B最小闭环协议.md)
- [09a-Top25试跑](docs/experiment-plans/09a-Top25试跑.md)
- [10-首次采纳正确答案盲标协议](docs/experiment-plans/10-首次采纳正确答案盲标协议.md)
- [11-自然错步与上游残差试验冻结协议](docs/experiment-plans/11-自然错步与上游残差试验冻结协议.md)
- [12-M1-mean-KL](docs/experiment-plans/12-M1-mean-KL.md)
- [12a-M1-CPU-smoke](docs/experiment-plans/12a-M1-CPU-smoke.md)
- [12b-M1-topk](docs/experiment-plans/12b-M1-topk.md)
- [12c-M1-W4](docs/experiment-plans/12c-M1-W4.md)
- [12d-M1-four](docs/experiment-plans/12d-M1-four.md)
- [13-ONPTQ-signal](docs/experiment-plans/13-ONPTQ-signal.md)

## 评测与分析

- [build_v3_prefix_pool.py](scripts/eval/build_v3_prefix_pool.py)
- [dec18_common.py](scripts/eval/dec18_common.py)
- [m1_cpu_smoke.py](scripts/eval/m1_cpu_smoke.py)
- [m1_topk_export.py](scripts/eval/m1_topk_export.py)
- [m1_topk_score.py](scripts/eval/m1_topk_score.py)
- [m1_w4_replay.py](scripts/eval/m1_w4_replay.py)
- [m1_w4_run.py](scripts/eval/m1_w4_run.py)
- [m1_w4_stats.py](scripts/eval/m1_w4_stats.py)
- [onptq_pair.py](scripts/eval/onptq_pair.py)
- [onptq_signal.py](scripts/eval/onptq_signal.py)
- [phase1a_annotate_prefixes.py](scripts/eval/phase1a_annotate_prefixes.py)
- [phase2b_error_alignment.py](scripts/eval/phase2b_error_alignment.py)
- [prepare_m1.py](scripts/eval/prepare_m1.py)
- [report_v3_baseline.py](scripts/eval/report_v3_baseline.py)
- [run_controlled_correction.py](scripts/eval/run_controlled_correction.py)
- [run_dec18_a.py](scripts/eval/run_dec18_a.py)
- [run_dec18_b.py](scripts/eval/run_dec18_b.py)
- [run_paired_close_probe.py](scripts/eval/run_paired_close_probe.py)
- [run_shared_first_step.py](scripts/eval/run_shared_first_step.py)
- [run_v3_decode.py](scripts/eval/run_v3_decode.py)
- [run_v3_phase1_behavior.py](scripts/eval/run_v3_phase1_behavior.py)
- [run_v3_phase2_attribution.py](scripts/eval/run_v3_phase2_attribution.py)
- [run_v3_phase2_verify_equivalence.py](scripts/eval/run_v3_phase2_verify_equivalence.py)
- [run_v3_phase2a_independent.py](scripts/eval/run_v3_phase2a_independent.py)
- [run_v3_phase2b_minloop.py](scripts/eval/run_v3_phase2b_minloop.py)
- [run_v3_phase3_scale_repair.py](scripts/eval/run_v3_phase3_scale_repair.py)
- [summarize_controlled_correction.py](scripts/eval/summarize_controlled_correction.py)
- [summarize_natural_first_error.py](scripts/eval/summarize_natural_first_error.py)
- [v3_pilot_power.py](scripts/eval/v3_pilot_power.py)
- [verify_dec18_outputs.py](scripts/eval/verify_dec18_outputs.py)
- [verify_m1_four.py](scripts/eval/verify_m1_four.py)
- [verify_m1_topk.py](scripts/eval/verify_m1_topk.py)
- [verify_onptq_signal.py](scripts/eval/verify_onptq_signal.py)

## 部署

- [run-1209-v3-phase0a](scripts/deploy/run-1209-v3-phase0a)
- [run-1209-v3-self-source](scripts/deploy/run-1209-v3-self-source)
- [run-dec18-pilot](scripts/deploy/run-dec18-pilot)

## 配套测试

- [test_controlled_correction.py](tests/test_controlled_correction.py)
- [test_dec18_inference.py](tests/test_dec18_inference.py)
- [test_m1_four.py](tests/test_m1_four.py)
- [test_m1_kl.py](tests/test_m1_kl.py)
- [test_m1_topk_score.py](tests/test_m1_topk_score.py)
- [test_m1_w4_replay.py](tests/test_m1_w4_replay.py)
- [test_m1_w4_stats.py](tests/test_m1_w4_stats.py)
- [test_natural_first_error.py](tests/test_natural_first_error.py)
- [test_onptq_pair.py](tests/test_onptq_pair.py)
- [test_onptq_signal.py](tests/test_onptq_signal.py)
- [test_paired_close_probe.py](tests/test_paired_close_probe.py)
- [test_phase2b_error_alignment.py](tests/test_phase2b_error_alignment.py)
- [test_shared_first_step.py](tests/test_shared_first_step.py)
- [test_v3_phase2b_minloop.py](tests/test_v3_phase2b_minloop.py)
