# 低精度推理实验文档

从[总实验报告](总实验报告.md)了解 Qwen3-4B 在 BF16 和 3 位权重量化下的正确率、思考长度与交付效率。查阅单次实验时，按研究问题对照事前协议、结果和原始记录。协议与报告分别编号。

| 研究问题 | 事前协议 | 结果 |
|---|---|---|
| 给定相同的正确前缀，下一步出错的概率如何变化？ | [共同正确前缀](experiment-plans/06-Phase1.5共同正确前缀单步协议.md) | [单步配对](experiment-results/07-Phase1.5-4-共同正确前缀单步配对.md) |
| 替换选定的投影矩阵能否减少自由续写中的首步错误？ | [投影替换](experiment-plans/09a-Top25试跑.md) | [替换试验](experiment-results/10-Top25投影替换试跑.md) |
| 额外思考发生在首次解出之前还是之后？ | [首次采纳正确答案](experiment-plans/10-首次采纳正确答案盲标协议.md) | [思考长度分解](experiment-results/11-首次解出前后的能力损失与额外思考.md)与[同题轨迹对读](experiment-results/12-未解出与慢解出的同题轨迹对读.md) |
| 修正错步或替换上游残差后，最终交付或首步判断如何变化？ | [两项干预](experiment-plans/11-自然错步与上游残差试验冻结协议.md) | [配对结果与评分敏感性](experiment-results/13-自然错步修正与上游残差置换.md) |

[全部实验方案](experiment-plans/) · [全部阶段报告](experiment-results/) · [原始结果索引](../results/README.md) · [论文与阅读笔记](literature/) · [运维手册](ops/) · [历史课题](../archive/README.md)
