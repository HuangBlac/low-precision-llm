# 强校准后纠错与长尾失效：相关工作

> 历史文献调研。现役文献与阅读笔记参见[总实验报告](../../docs/总实验报告.md#资料索引)。

2026 年 12 月 9 日 · [当前研究主线](../../docs/experiment-plans/03a-研究假设与验证顺序.md) · [此前文献总表](相关论文.md)

最贴近的两篇是 **QWER** 和 **Ballon 等的轨迹探针**。前者已经在 CoT 校准后的 Qwen3-4B 3 位 GPTQ 按题测过残余损失，后者已经用跨模型接续错误前缀测过脱困和锚定。当前需要检验的交点是：在**同一条含已知错误的中段前缀**上，强校准 W3A16 相对 BF16 的残余差距是否特异地表现为根因定位或修正能力下降，并能否通过组件替换恢复。

## 第一批精读

| 论文 | 已覆盖的现象或方法 | 对本项目的具体影响 |
| --- | --- | --- |
| **QWER** · Shin，2026，表 1、§4、§6 | 对 Qwen3-4B-Thinking-2507 做思考轨迹校准的 3 位 GPTQ。AIME 2025 的 30 题各采样 4 次，正确率 77.5% → 55.0%，平均长度 +3.1% 且区间跨零，每个正确答案的 token 成本 +45%。量化权重用 BF16 反量化仿真评测，未测真实 3 位解码速度。后续 KL-only 校准重加权降低留出 KL，未验证 AIME 正确率恢复。 | 校准后残余损失和逐 token KL 重加权都已有直接先例。在扩题时预先区分错解、闭合截断与长度开销，并按题聚类。修复阶段的判据应包括纠错、完整交付和真实内核表现。[原文](https://arxiv.org/abs/2612.01177) |
| **Probing the Trajectories of Reasoning Traces in Large Language Models** · Ballon 等，2026，§2.2–2.3、§3.3 | 把同模型或其他模型的部分轨迹喂回目标模型。在 GPQA Diamond 和 MMLU-Pro 比较立即作答和自由续写。较强模型可从错误轨迹恢复，自由续写比立即作答更能脱困并减少复述原错。含长度、结构或 token 内容对照。 | 跨模型前缀交换和「错误锚定」有直接行为先例。可复用自由续写与匹配对照，课题聚焦同一底模的 BF16/W3A16 以及可验证数学步骤。该文的复述错答案可借鉴为指标，但本项目应另外验证是否修正了具体错误关系。[§3.3](https://arxiv.org/html/2601.23163v1#S3.SS3) |
| **LLMs cannot find reasoning errors, but can correct them given the error location** · Tyen 等，ACL Findings 2024 | 用 BIG-Bench Mistake 将找错与纠错分开，回溯时提供真实错误位置以测量已定位情况下的纠错能力。 | 看出矛盾、锁定根因步骤和修正根因分别计分。在等长且不泄露解法的提示下增加「告知错误位置」条件。如果量化差距在告知位置后消失，定位困难是更直接的解释。[原文](https://aclanthology.org/2024.findings-acl.826/) |
| **Quantized Reasoning Models Think They Need to Think Longer, but They Do Not** · Lotfi 等，2026，§4.2–4.3、§5 | 在相同生成前缀上比较 BF16 与 3 位 AWQ 的逐位置 KL，观察高熵位置和犹豫措辞，并用 logit 惩罚抑制过度思考标记。 | 同前缀逐位置分布差和分叉不确定性已有直接覆盖。保留 BF16 熵、逐位置 KL 和犹豫词惩罚作对照，检验语义纠错边际是否提供增量。分别记录「已经答对但未交付」和「仍需纠正根因」。[原文](https://arxiv.org/html/2606.00206v1) |
| **Why Do Some Inputs Break Low-Bit LLM Quantization?** · Chang 等，EMNLP 2025，§5–6 | 用 3–4 位权重量化、早退读出和跨模型激活替换研究输入敏感性，在其设定中观察到后层残差及 MLP gate 对困惑度的重要性。 | 跨精度激活替换、本层和上游漂移的区分应视为已有方法。将 RMSNorm、残差流与 MLP gate 纳入候选，使用纠错边际和实际续写作为读出，并检验 attention 等其他组件。[原文](https://aclanthology.org/2025.emnlp-main.168/) |

## 第二批按实验环节查阅

| 环节 | 文献与已覆盖内容 | 项目中的对应对照 |
| --- | --- | --- |
| 端到端代价 | **Lian 等，Quantization Inflates Reasoning**（EMNLP 2026）报告低比特生成的 token 膨胀、语义重复与服务耗时，并考察数学轨迹校准。**Alimaskina 等，Extreme Low-Bit Inference**（2026）报告 2 位 Qwen3 的循环和未闭合，并做 FP16 规划和触发回退。 | 固定长度解码与自然生成分开测速。2 位失败分类和高精度回退可作功能对照，3 位结果需要自行验证。[Lian](https://aclanthology.org/2026.emnlp-main.2059/) · [Alimaskina](https://arxiv.org/abs/2606.02011) |
| 强校准与长历史 | **AYOT**（Wang 等，2026）使用高精度底模生成的推理轨迹与答案校准，主设定为三值。**LAQuant**（Choi 等，2026）将推理域校准与一层 lookahead 损失结合，是层级 weight-only QAT。**RECAP**（2026）动态重建低精度历史缓存并按之后的注意力读取监督缓存误差，重点为 W4A4KV4 等设置。 | 引入匹配的普通推理位置和长历史控制。用相同 token 历史区分表征误差与生成历史本身变化。`W3A16` 的 BF16 KV cache 仍会读到由量化权重所产生的表征，和 KV 数值低比特化是两种实验条件。[AYOT](https://arxiv.org/abs/2608.01078) · [LAQuant](https://arxiv.org/abs/2605.08755) · [RECAP](https://arxiv.org/abs/2610.15259) |
| 纠错与旧错延续 | **How Language Model Hallucinations Can Snowball**（Zhang 等，2023）在问答上展示模型会为既有错答生成额外错误。**SCoRe**（Kumar 等，2024）强调自生成错误分布对多轮纠错训练的影响。**UPTURN**（Jeon 等，2026）在失败轨迹上学习重定向点，并比较匹配预算下的行内干预与新用户轮次。 | 在同题以保留旧错、修正旧错、等长无关改写构造配对。单独统计自然脱困、提示后脱困和正确前缀被误伤。额外提示属于独立干预条件。[Snowball](https://arxiv.org/abs/2305.13534) · [SCoRe](https://arxiv.org/abs/2409.12917) · [UPTURN](https://arxiv.org/abs/2610.13672) |
| 闭合与解码 | **ThinkBrake** 用继续词元和闭合标记的 log-prob margin 做提前停止。**RATIO** 基于高精度与量化模型的分布差，为模型选取推理 token 并设置各自的解码惩罚。 | 预算匹配下保留闭合偏置／提前停止与犹豫词偏置作为竞争解释。同步观察正确率和纠错成功率，以识别只缩短输出的干预。[ThinkBrake](https://aclanthology.org/2026.findings-acl.1095/) · [RATIO](https://arxiv.org/abs/2609.39801) |
| 组件归因与 scale | **AtP\***（Kramár 等）用梯度近似筛选激活替换，分析假阴性。**Zhang & Nanda**（ICLR 2024）展示 patching 对指标和 corruption 构造敏感。**GuidedQuant**（Kim 等）将下游目标的敏感度纳入权重量化。**QDA**（Li 等，2026）以留出推理轨迹 KL 快筛，再用长生成检查循环。 | $S_l$ 的一阶结构与归因近似已有方法先例，报告应把增量放在纠错目标与真实权重扰动。精确替换检验候选组件，保留随机组件、普通 KL 和等预算 scale 对照。长生成验收独立于代理分数。[AtP*](https://deepmind.google/research/publications/68553/) · [Patching 指南](https://proceedings.iclr.cc/paper_files/paper/2024/hash/06a52a54c8ee03cd86771136bc91eb1f-Abstract-Conference.html) · [GuidedQuant](https://arxiv.org/abs/2505.07004) · [QDA](https://arxiv.org/html/2611.23388v1) |

## 研究定位与直接改动

- **阶段 0**以 QWER 为近邻报告残余质量、长度、截断和每个正确答案的成本。其 32,768-token 生成预算、模型版本和 AIME 分布都与本项目不同。我们现有 16,384-token 档可以作为一个受控操作点，另用等预算或预算敏感性对照审查长尾。
- **行为复验**参考 Ballon 与 Tyen，在同一数学前缀下区分矛盾发现、错误定位和正确修正。固定绝对前缀长度与剩余预算，用独立标定避免 BF16 成功进入样本筛选后再充当比较结果。优先测试「精度 × 旧错保留」的交互，同时保留正确前缀对照。
- **机制试验**先用普通熵、逐位置 KL、闭合 margin 与纠错候选边际对比，再按 $S_l$ 排序组件做精确双向替换。最后复验修复对自由续写、正常长题与真实后端交付效率的影响。首分叉 token 继续作回放索引，语义枢轴由可核验的修正动作确定。

本轮检索直接覆盖了强校准残余、前缀接续、行为纠错和低比特组件定位的各自先例。尚需实验证成的组合是：**同底模、同前缀、等预算下的量化特异性纠错缺口，以及该缺口能否经局部组件干预恢复。**
