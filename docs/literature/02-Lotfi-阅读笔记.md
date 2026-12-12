# Lotfi 等《Quantized Reasoning Models Think They Need to Think Longer, but They Do Not》阅读笔记

Sanae Lotfi、Polina Kirichenko、Steven Li、Zechun Liu，2026。[本地 PDF](02-Lotfi-Quantized-Reasoning-Models.pdf) · [arXiv:2606.00206v1](https://arxiv.org/abs/2606.00206v1)

## 实验结论

- §4.2 在 DeepSeek-R1-Distill-Qwen-1.5B 的 MATH-500 错例中区分「曾得到正确答案，最终却没有正确交付」。3 位 AWQ 下，该类错误为 139/265，占错误的 52%，BF16 为 19/72。这个比例对应特定模型、量化方案和题集。
- §4.3 在相同生成前缀上比较 BF16 和 3 位 AWQ 的下一词元分布。逐位置 KL 与 BF16 熵的 Spearman 相关系数为 0.92。高偏差位置常出现犹豫或重开分支的词元。附录 A 的 GPTQ 使用数学推理轨迹校准，AWQ 使用 Pile 语料，因此诊断与我们的数学轨迹校准 GPTQ 存在配方差异。
- §5 对 50 个犹豫与转向词元施加固定 logit 惩罚。Qwen-1.5B 的词表消融跨配置与任务取平均，思考长度下降 12%–23%，准确率平均持平或小幅提升。论文还用随机词元、高 KL 词元、低 KL 词元和反向加偏置作对照。 [原文 §4–5](https://arxiv.org/html/2606.00206v1#S4)

## 与项目的关系

同前缀逐位置 KL、熵与静态词元惩罚都已有直接先例。当轨迹已经算对时，减少继续怀疑可能有用。当轨迹含有未修正的错误时，类似措辞也可能开启必要的纠错。项目需在数学上可核验的错误前缀上测量真实修正，并以普通熵、逐位置 KL 和该词表惩罚为对照，判断定向修复是否带来额外收益。 [项目总实验报告](../总实验报告.md)
