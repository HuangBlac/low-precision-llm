# 低精度推理实验文档

先读[项目进度与决策](PROGRESS.md)，再按问题查[总实验报告](总实验报告.md)、[个人假设](../human.md)、[原始结果](../results/README.md)和[文献对照](literature/2026-12-15-量化反馈与推理收益.md)。

## AIME 与缩放因子优化

| 要核对的问题 | 方案和证据 |
|---|---|
| 量化前后有多大差距？ | [四种子基线](experiment-results/19-AIME2425-BF16-W3基线.md) |
| 正例、教师 KL 和单对偏好分别改变了什么？ | [初版](experiment-plans/14-W3-scale-preference.md) · [调整组](experiment-plans/14b-W3-success-vs-teacher.md) · [首种子结果](experiment-results/20-W3-scale-AIME.md) |
| 为何出现不同的正负样本数，哪些片段已经评分？ | [校准标签和固定前缀复核](experiment-results/21-校准标签和固定前缀复核.md) · [训练和复核脚本](../scripts/README.md) |
| 为什么暂停短分支校准？ | [事前协议](../archive/inference-2026-12-15/docs/experiment-plans/13-ONPTQ-signal.md) · [实际结果](../archive/inference-2026-12-15/docs/experiment-results/18-ONPTQ-signal.md) · [未实施的加权 GPTQ 讨论稿](../archive/inference-2026-12-15/docs/短分支加权GPTQ.md) |

## 已归档的行为与机制实验

[归档目录](../archive/inference-2026-12-15/README.md)包含全部历史协议、报告、脚本与测试。协议与报告分别编号。阶段报告中的后续建议保留当时口径。原始文件与复核命令见[结果索引](../results/README.md)。

| 研究问题 | 事前协议 | 结果 |
|---|---|---|
| 参考轨迹平均 KL 能否预测正确交付率排序？ | [W4](../archive/inference-2026-12-15/docs/experiment-plans/12c-M1-W4.md) 与 [W3](../archive/inference-2026-12-15/docs/experiment-plans/12d-M1-four.md) | [四配方比较](../archive/inference-2026-12-15/docs/experiment-results/17-M1-four.md) |
| 给定相同的正确前缀，下一步出错的概率如何变化？ | [共同正确前缀](../archive/inference-2026-12-15/docs/experiment-plans/06-Phase1.5共同正确前缀单步协议.md) | [单步配对](../archive/inference-2026-12-15/docs/experiment-results/07-Phase1.5-4-共同正确前缀单步配对.md) |
| 替换选定的投影矩阵能否减少自由续写中的首步错误？ | [投影替换](../archive/inference-2026-12-15/docs/experiment-plans/09a-Top25试跑.md) | [替换试验](../archive/inference-2026-12-15/docs/experiment-results/10-Top25投影替换试跑.md) |
| 额外思考发生在首次解出之前还是之后？ | [首次采纳正确答案](../archive/inference-2026-12-15/docs/experiment-plans/10-首次采纳正确答案盲标协议.md) | [思考长度分解](../archive/inference-2026-12-15/docs/experiment-results/11-首次解出前后的能力损失与额外思考.md)与[同题轨迹对读](../archive/inference-2026-12-15/docs/experiment-results/12-未解出与慢解出的同题轨迹对读.md) |
| 修正错步或替换上游残差后，最终交付或首步判断如何变化？ | [两项干预](../archive/inference-2026-12-15/docs/experiment-plans/11-自然错步与上游残差试验冻结协议.md) | [配对结果与评分敏感性](../archive/inference-2026-12-15/docs/experiment-results/13-自然错步修正与上游残差置换.md) |

[投稿里程碑](NeurIPS2027投稿里程碑.md)区分内部日期与研究建议。12 月 11 日的[首错假设原稿](../archive/inference-2026-12-15/docs/1218一页研究主张.md)及[当时的 PDF](../archive/inference-2026-12-15/docs/1218一页研究主张.pdf)保留供核对试验门槛，两项开发试验已在 12 月 12 日[完成并复核](../archive/inference-2026-12-15/docs/experiment-results/13-自然错步修正与上游残差置换.md)。

[现役实验方案](experiment-plans/) · [现役阶段报告](experiment-results/) · [原始结果索引](../results/README.md) · [论文与阅读笔记](literature/) · [运维手册](ops/) · [历史课题](../archive/README.md)
