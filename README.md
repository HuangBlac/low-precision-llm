# 低精度推理效率｜Qwen3-4B 数学解题实验

作者 黄南樵（Huang Nanqiao） · [个人主页 huangblac.com](https://huangblac.com/) · [GitHub @HuangBlac](https://github.com/HuangBlac)

**模型生成得更快，每分钟就能答对更多题吗？** 在 A100 40 GB 上，3 位权重量化让 Qwen3-4B 的固定长度生成吞吐提高了约 32%。在自然解题时，每分钟答对的题数随采样种子而变，一轮下降，另一轮略有上升。

[总实验报告](https://github.com/HuangBlac/low-precision-llm/blob/main/docs/总实验报告.md) · [实验方案与阶段报告](https://github.com/HuangBlac/low-precision-llm/blob/main/docs/README.md) · [原始结果](https://github.com/HuangBlac/low-precision-llm/blob/main/results/README.md) · [论文与阅读笔记](https://github.com/HuangBlac/low-precision-llm/blob/main/docs/literature/README.md)

## 生成速度与解题效率

我们在同一批 MATH-500 开发题上比较 BF16 和 W3。W3 使用 BF16 数学推理轨迹校准，以 GPTQ 将权重量化到 3 位，激活保留 16 位。每题最多生成 16,384 个 token，模型结束思考且最终答案判对才计入正确完成。

| 采样种子 | 正确完成率（BF16 → W3） | 平均输出长度变化 | 每分钟正确完成题数（BF16 → W3） |
|---|---:|---:|---:|
| 135725581 | 93.36% → 86.33% | +10.16% | 11.49 → 10.26 |
| 174438191 | 93.36% → 89.45% | +3.22% | 11.17 → 11.51 |

两轮各测 256 题。W3 每秒能生成更多 token，但每题生成得更长，答对的题也更少。三者共同决定每分钟能答对多少题。[测速设置与完整结果](https://github.com/HuangBlac/low-precision-llm/blob/main/docs/experiment-results/03-双种子基线与前缀续写.md)

## 差距出在哪里？

- **没解出，还是解出后没答对？** 在 BF16 答对、W3 未通过评测的 33 对回答中，21 条 W3 轨迹未见模型推导并采纳正确答案，11 条已经解出却在后续思考、作答或评分环节失分，1 条无法判定。[逐条复核](https://github.com/HuangBlac/low-precision-llm/blob/main/docs/experiment-results/11-首次解出前后的能力损失与额外思考.md)
- **额外思考花在哪里？** 在双方都答对、W3 至少多思考 1,024 个 token 且能定位双方首次解出时刻的 73 对回答中，约 61% 的净增思考量发生在解出之前，39% 发生在解出之后。[分段统计](https://github.com/HuangBlac/low-precision-llm/blob/main/results/2026-12-11-first-adopted-answer/summary.json)
- **前面的推理都正确，下一步呢？** 在另一组 508 道题上，两个模型从完全相同的正确前文继续推理。第一项新数学推断被判错的比例从 BF16 的 6.99% 升至 W3 的 14.57%。[共同前缀实验](https://github.com/HuangBlac/low-precision-llm/blob/main/docs/experiment-results/07-Phase1.5-4-共同正确前缀单步配对.md)

单步错误能解释多少整题损失？在 12 道题、两个种子的小规模试验中，直接修正错步和保留错误的等长改写都答对了 20/24，逐对结果相同。[干预试验](https://github.com/HuangBlac/low-precision-llm/blob/main/docs/experiment-results/13-自然错步修正与上游残差置换.md)

## 复现实验

主实验在 A100 40 GB 上使用 vLLM，W3 通过 Humming 原生内核运行。按[环境说明](https://github.com/HuangBlac/low-precision-llm/blob/main/envs/README.md)准备量化和推理依赖，再查看[评测脚本](https://github.com/HuangBlac/low-precision-llm/blob/main/scripts/eval/run_vllm_overthinking.py)与[结果校验方法](https://github.com/HuangBlac/low-precision-llm/blob/main/scripts/README.md)。模型检查点与大型数据包需另行准备。
