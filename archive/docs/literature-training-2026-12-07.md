# 混合精度训练相关论文

更新至 2026 年 12 月 7 日。围绕[本项目的 L4 对照](../../nanoGPT/README.md)，最先读 INF 图 7、Fishman 等人的图 3 和 InfiR2 图 4。三张图分别回答：训练已经失稳后能否挽回、哪个算子会引发失稳，以及采用更好的固定 FP8 配方时还剩多少质量差距。

## FP4 预训练与低频事实

Chang Lu、Mengjiao Zhang（2026）。*What the Loss Curve Misses: FP4 Pretraining Slows the Acquisition of Rare Facts*. arXiv:2611.12832v1 [cs.LG]，11 月 9 日。[原文](https://arxiv.org/abs/2611.12832v1) · [本地 PDF](papers/2611.12832v1.pdf) · [Step 中文译文与摘要](papers/2611.12832v1-中文.md)

| 对照 | 纯合成传记 | 传记混入 FineWeb-Edu |
|---|---:|---:|
| 固定训练词元数，各自用训练配方前向评估 | 1.32 倍 | 1.52 倍 |
| 固定训练词元数，两组统一用 BF16 前向评估 | 1.26 倍 | 1.30 倍 |
| 匹配验证损失，各自用训练配方前向评估 | 1.25 倍 | 1.22 倍 |

表中倍数指基础 NVFP4 相对 BF16 达到相同召回率所需的曝光次数。两种语料中的目标事实都是人工生成的，主评测用训练中见过的句式预测属性值的首个词元。混合语料中，曝光 8 次及以下的事实很少被学会，支撑倍数估计的主要是约 10 至 100 次曝光之间的召回曲线。[原文第 3–4 节](https://arxiv.org/html/2611.12832v1#S4)

与本项目关系最密切的是末段切回 BF16 的实验。作者已经按切换前后拆分事实，发现切换后才出现的事实仍保留部分最终召回差距。我们的第一项区分是记录首次曝光所带来的提升和停止曝光后的回落，第二项是比较等预算的集中与分散干预能否改变随后遇到的新事实。原论文第 6 节提供前例，项目草稿第三、四节给出因果对照和等预算检验。[原论文第 6 节](https://arxiv.org/html/2611.12832v1#S6) · [项目引言与实验设计](../../archive/docs/drafts/ChineseScratch.md)

### 低频事实机制的最接近先例

截至 2026 年 12 月 3 日，以 Lu 和 Zhang 的原文及参考文献为起点，在 arXiv、OpenReview、PMLR、ACL Anthology 的公开页面按标题与关键词检索。关键词包括 FP4 / NVFP4、forward bias、precision switch、factual acquisition、forgetting、attention patching、long-tail knowledge 和 API frequency，同时检索了 11 月 9 日以来引用原文标题的公开页面。以下是与拟议实验重合最多、或给出不同结果的原始研究。

| 研究问题 | 已有研究做到哪里 | 本项目仍须回答 |
|---|---|---|
| 同一损失下是否会少记事实 | Lu 和 Zhang 已做等词元、等损失及共同 BF16 读出，还比较了单独量化前向、反向和末段切回 BF16。基础 NVFP4 在自然背景下匹配损失且共同读出为 1.11 倍，95% 区间 0.97 至 1.26。[第 4–6 节与附录 A](https://arxiv.org/html/2611.12832v1#S4) | 单条事实的首次更新损失、随后保留和最终可检索性，各自贡献多少。 |
| 低比特训练能否定位知识故障 | *Linger and Lose* 在三元权重训练中定位了由学习率停留引发的输出头异常，还用改变目标可预测性的干预消除了塌缩。[论文](https://arxiv.org/abs/2609.32902) | 在 FP4 矩阵乘法、较平稳的平均损失和有限曝光下，哪条路径可被干预并恢复。 |
| 前向误差与具体输入的关系 | *What Matters for NVFP4 Training?* 对高精度层和梯度去偏做过消融，指标主要是损失和下游准确率。*Why Do Some Inputs Break Low-Bit LLM Quantization?* 用激活替换定位了训练后权重量化的敏感组件，作者在 FineWeb 和 PopQA 上观察到长尾样本相对较少受影响。[NVFP4 配方对照](https://arxiv.org/abs/2610.24343) · [训练后量化的输入差异](https://aclanthology.org/2025.emnlp-main.168/) | 在共同 BF16 读出下，仅改训练前向，纠正特定误差能否恢复目标事实的写入及延迟表现。 |
| 新事实、训练历史与共享回路 | Zucchet 等在合成事实学习中，把不同训练阶段的参考注意力模式提供给同初始化模型，检验共享回路形成与学习平台期的关系。精度切换也有保留优化器状态的 BitNet 先例。[注意力干预及附录 D](https://arxiv.org/html/2503.21676) · [BitNet 精度切换](https://aclanthology.org/2025.findings-acl.694/) | 两种精度历史在共同 BF16 更新下的差异，有多少随优化器状态改变，有多少能被特定参数或激活干预恢复。 |
| 逐次习得与曝光间遗忘 | Chang 等已经追踪事实注入后的概率增益及遗忘。持续事实学习也已有后续数据干扰与重放实验。[逐次习得](https://arxiv.org/abs/2406.11813) · [事实间干扰](https://arxiv.org/abs/2411.07175) · [持续预训练与事实重放](https://proceedings.mlr.press/v306/wang26go.html) | 同一已掌握事实、相同背景流与固定间隔下，精度如何改变保留；相似背景与无关背景之间是否存在额外差异。 |
| 自然长尾的实际代价 | Kandpal 等把自然问答与预训练语料中的支持文档数联系起来；已有工作直接按语料中关系事实的频次比较学习效率。CloudAPIBench 用合法接口调用评估低频 API，还实测了查阅文档的收益。[自然问答](https://proceedings.mlr.press/v202/kandpal23a.html) · [关系事实频率](https://aclanthology.org/2025.l2m2-1.3/) · [CloudAPIBench](https://arxiv.org/abs/2407.09726) | 在可审计的相同训练数据和实际任务需求下，低精度额外造成多少失败，检索、再曝光或针对性升精度各能以什么成本恢复。 |

检索所见最接近的组合是 Lu 和 Zhang 的精度切换分组加上 Zucchet 等的回路干预。目前未检出在模拟 NVFP4 预训练中同时完成以下整组验证的论文：按事实控制曝光，分离一次写入与停止曝光后的变化，干预一个可定位的内部状态，并在改写或真实任务上复验。这个判断适用于上述公开检索范围。每项实验均有相似先例，组合的新意取决于同一个机制能否给出跨实验可检验的预测。

## 平均损失接近时，哪些任务会退化？

2026 年 12 月 3 日检索。下表以各论文同模型、同配方的读数作比较。困惑度（PPL）按同一评测协议换算为平均负对数似然时，损失差为 $\ln(\mathrm{PPL}_{低精度}/\mathrm{PPL}_{基线})$，单位为 nat/token。常规验证文本与专项任务的测试输入可以不同，这正是两种指标可能分离的原因。图上读取的数值标为约数。

| 场景与低精度发生的位置 | 平均指标 | 同一设置下出现的后果 |
|---|---|---|
| **在训练时学会少见事实**。40M 架构的合成传记预训练，仅反向矩阵乘模拟 NVFP4，前向使用 BF16 | 验证损失平均增加约 0.1% | 同一训练词元数下，达到 BF16 同等召回率需要 1.13 倍曝光，95% 区间 [1.04, 1.21]。这是训练造成的差距。[Lu 和 Zhang，第 5 节](https://arxiv.org/html/2611.12832v1#S5) |
| **从长文档同时找回多个指定值**。LLaMA-2-7B-32K，推理时使用 KVQuant 3 位缓存，1% 离群值单独保留 | 在 32K 上下文，WikiText-2 的 PPL 约 4.93 → 5.02，损失差约 +0.02 nat/token（图 3 读数） | RULER 多查询检索得分 64.50 → 54.45；整个 RULER 平均分 56.40 → 53.65。相同配置的简单 32K 单口令检索仍是 50/50。对缓存精度的敏感性随检索任务改变。[KVQuant，图 3、表 2 和表 4](https://arxiv.org/pdf/2401.18079#page=8) |
| **韩语多轮回答的质量**。Mi:dm-7B，推理权重使用 AWQ 4 位，激活为 16 位 | 韩语教材 PPL 为 5.71 → 5.97，损失差约 +0.045 nat/token | 在韩语版 MT-Bench 上，与 16 位答案配对，GPT-4 裁判给出的量化组败率为 62%。这是偏好指标。另一组同为 4 位的 RTN 与 QDPO 在英语 WikiText-2 上 PPL 为 15.16 和 15.55，败率却从 69% 降到 40%。[Lee 等，表 1 与表 4](https://aclanthology.org/2024.acl-long.612/) |
| **部署后安全拒答发生翻转**。Mistral-7B-Instruct-v0.2，推理时模拟 4 位 KV 缓存 | WikiText-103 PPL 为 5.22 → 5.37，损失差约 +0.028 nat/token | AdvBench 上，总拒答率从 63.1% 变为 61.9%，但原本拒答的问题中有 15.2% 转为应答。同论文还在 RTX 3090 的 vLLM 上另测 Qwen2.5-7B 的实际 FP8 缓存，表 26 给出行为翻转，该硬件对照的配对 PPL 未列在表中。[Xu 等，附录表 15、16、26](https://arxiv.org/pdf/2606.09864) |
| **依赖全精度特征的内部审计**。Gemma-2-2B，权重就近舍入到 INT7 | 论文附录 C 的固定样本复核中，平均损失 6.2134 → 6.1520 | 固定稀疏自编码器读出时，18.7% 的活跃特征偏离原有激活模式。该结果影响解释工具的可迁移性，不能把这个比例直接解释为遗失的知识或错误回答。[Duan，第 4 节与附录 C](https://arxiv.org/html/2606.03002) |
| **推理服务的吞吐**。Qwen-7B-Chat，BF16 与 LLM.int8()，A100 80GB SXM，输入 256 词元、生成 512 词元 | WikiText-2 PPL 为 8.67 → 8.68，损失差约 +0.0012 nat/token | 显存从 15.14 降至 9.23 GB，解码速度从 37.67 降至 7.19 词元/秒。该项反映特定软件与硬件的代价，可与任务质量分开引用。[Findings of ACL 2024，附录表 7、8](https://aclanthology.org/2024.findings-acl.726/) |

**自然事实问答也有逐题实例。** Jaiswal 等的图 1 中，原版 Vicuna-7B 能答出 Allen Konigsberg 的艺名是 Woody Allen，4 位 GPTQ 版本给出无关答案。它展示了一次真实实体的特定失败；图中个例不足以估计低频事实的总体错误率，也没有控制该人物在预训练中的曝光次数。[LLM-KICK，图 1](https://arxiv.org/pdf/2310.01382#page=2)

**真实词汇的语义损伤。** Singh 等测试了已发布的 GGUF 量化模型和 429 个罕见英语单词。降到 Q2 时，Qwen2.5-7B 与 Granite-4.0-H-1B 相对各自基线的 WikiText-2 PPL 分别增加 44.7% 和 47.6%，但释义表现分别相对下降 3.6% 和 43.6%。这组比较支持“相近的 PPL 惩罚可对应很不同的语义损伤”。两个 PPL 升幅都很明显，实验发生在训练后的压缩阶段。[原文第 4.8 节](https://arxiv.org/html/2610.04403v1#S4.SS8)

**原生训练的证据边界。** NVIDIA 报告了在 B200 上训练 1 万亿词元的两个 8B 架构，NVFP4 损失略高，所列常用下游基准总体与 BF16 接近。测试范围没有覆盖逐条控制曝光的罕见知识。现有证据允许把“原生大规模训练会在哪些真实低频任务上留下差距”写成研究问题。低频 API 调用已有可执行的评测场景，仍需要同一训练流的原生精度对照才能把失败归因于训练舍入。[NVIDIA 的原生训练与表 1](https://developer.nvidia.com/blog/using-nvfp4-low-precision-model-training-for-higher-throughput-without-losing-accuracy/) · [CloudAPIBench](https://arxiv.org/abs/2407.09726)

## FP8 在哪里掉质量，BF16 能救回什么？

| 论文或技术报告 | 原文证据 | 对本项目的意义 |
|---|---|---|
| **INF’s Open-Source Large Language Models**（2024） | 图 7 从第 94,000 步的同一个 FP8 检查点分叉。继续用 FP8 时训练损失向上波动，改用 BF16 后训练损失持续下降。图 6 单独展示反方向切换时的首步校准。 | 本项目的分叉对照改用固定留出集损失，并用全程 BF16 衡量已形成的差距。三个种子中有一个在分叉前超过门槛，该种子回退后的差距扩大。[单卡实测](../../nanoGPT/results/l4-recovery-768-01/summary.json) · [图 6–7](https://s.infly.cn/f/img/pdf/inf_34b_tech_report.pdf#page=10) |
| **Scaling FP8 Training to Trillion-Token LLMs**（Fishman 等，ICLR 2025） | 在 Llama 2 7B 长程训练中，SwiGLU 放大异常激活，采用延迟缩放的 FP8 配方失稳。让 MLP 下投影保留高精度可以防止发散，Smooth-SwiGLU 也能恢复稳定。 | 给出了可定位到算子的失效机制。本文测的是预防发散。当前 nanoGPT 用 GELU，是否有相同机制需要另测。[图 2–3、表 3](https://arxiv.org/html/2409.12517v2#S4.SS4) |
| **InfiR2: A Comprehensive FP8 Training Recipe for Reasoning-Enhanced Language Models**（Wang 等，2025，讨论采用 v1） | 在 Qwen 系列继续预训练与监督微调中，权重按块、激活按词元缩放。Qwen2.5-1.5B 的 160B 词元继续预训练中，FP8 与 BF16 的损失曲线接近。 | 若逐张量 FP8 确实掉质量，应加入细粒度固定 FP8 对照，检验问题是否来自缩放粒度。[第 4 节、图 4](https://arxiv.org/html/2509.22536v1) |
| **Command A: An Enterprise-Ready Large Language Model**（Cohere，2025） | 作者报告全程 FP8 出现轻微下游性能损失，训练初期采用一些 BF16 步后恢复。 | 评估对象是下游能力。论文未给出从已受损检查点恢复的对照或单次切换耗时。[第 2.4 节](https://cohere.com/research/papers/command-a-technical-report.pdf#page=4) |
| **GNMR: Runtime Stability Control for Low-Precision Large Language Model Training**（Kong 等，2026） | 按当前梯度范数相对历史均值的变化，让部分计算单元回退。LLaMA-2 1.3B 实验中，固定 FP8、动态回退、固定 BF16 分别为 1.266、1.264、1.294 秒/步，对应验证困惑度 15.18、15.10、15.06。 | 已有按块回退的质量和整步计时。前两组相差 2 ms，数据不足以判断谁更快，也没有隔离一次整模型切换的耗时。[第 5.2 节、表 2 和表 4](https://arxiv.org/html/2606.00539v1#S5.SS2) |

## FP8 反向传播的收益花在哪里？

| 论文或技术报告 | 原文证据及适用条件 |
|---|---|
| **DeepSeek-V3 Technical Report**（DeepSeek-AI，2024） | 线性层前向、输入梯度和权重梯度的矩阵乘法采用 FP8。报告讨论在线量化引入的读写、转置与累加精度，也给出输入梯度对缩放粒度敏感的消融。对照本地结果时要区分 H800 上的细粒度配方与 L4 上的逐张量配方。[第 3.3、3.5 节](https://arxiv.org/html/2412.19437v2#S3.SS5.SSS2) · [附录 B](https://arxiv.org/html/2412.19437v2#A2.SS2) |
| **LLMQ: Efficient Lower-Precision Pretraining for Consumer GPUs**（Schultheis、Alistarh，2025） | 在产生激活的算子内统计最大绝对值，并融合量化与转置。在同属 Ada 架构的单张 RTX 4090 上，0.5B 模型在相同微批量下约为 BF16 的 39k 对 FP8 的 47k 词元/秒。可用于比较怎样减少额外显存读写。[第 3 节、表 1 和表 7](https://arxiv.org/html/2512.15306v1) |
| **CoMERA: Computing- and Memory-Efficient Training via Rank-Adaptive Tensor Optimization**（NeurIPS 2024） | 附录在 L4 上测量不同形状低秩线性层的前向加反向。较小运算的精度转换可以抵消低精度乘法收益。硬件与本项目相同，低秩算子和高精度基线有别，不能直接拿加速比对标。[附录 A.11、表 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/8d35d225230a9d77b29c1dd300e48ad9-Paper-Conference.pdf#page=18) |
| **FP8-Flow-MoE: A Casting-Free FP8 Recipe without Double Quantization Error**（Wang 等，2025） | 通过考虑缩放方向的转置和融合算子，减少 MoE 训练中显式类型转换。可借鉴其数据布局分析，端到端数字还包含专家并行通信。[第 3 节、表 2](https://arxiv.org/html/2511.02302v1#S4.SS2) |
| **µnit Scaling: Simple and Scalable FP8 LLM Training**（Narayan 等，2025） | 调整模型参数化和各处分量的尺度，使隐藏线性层可以使用静态缩放，省去动态求极值。该路径改变训练配方，本项目的内核对照则保持模型固定。[论文](https://arxiv.org/abs/2502.05967) |

## 调度、优化器状态与质量指标

| 论文 | 实验与可借鉴之处 |
|---|---|
| **Better Schedules for Low Precision Training of Deep Neural Networks**（Wolfe、Kyrillidis，2024） | 比较了循环精度调度，并在 CIFAR-10 上比较等长低精度窗口放在不同位置的效果。语言建模实验使用 Penn Treebank 上的 LSTM。可借鉴其固定预算对照设计。[第 4.4、5.1 节](https://arxiv.org/html/2403.02243v1#S5.SS1) |
| **LESS: Selecting Influential Data for Targeted Instruction Tuning**（Xia 等，ICML 2024） | 用目标验证样本的梯度与 Adam 更新方向估计训练样本的影响。讨论精度扰动时可借鉴这种度量。论文直接验证的任务是指令数据选择。[论文与正式书目信息](https://proceedings.mlr.press/v235/xia24c.html) |

## 推理量化配方搜索与部署闭环

Xingyang Li、Tianlang Zhao、Song Han、Ligeng Zhu（2026）。*QDA: Closed-Loop LLM Quantization Design with Agents*。arXiv:2611.23388v1 [cs.LG]，11 月 17 日。[原文](https://arxiv.org/abs/2611.23388v1) · [本地 PDF](papers/2611.23388v1.pdf) · [阅读与理解笔记](papers/2611.23388v1-阅读笔记.md)

针对不同模型和位宽下最优 PTQ 配方不通用、推理模型完整评测耗时 23–86 GPU-小时的问题，QDA 用编码 Agent 在隔离沙盒中组合 21 种 PTQ 原子方法，在真实 vLLM 内核内部以缓存 Top-128 + 剩余桶计算分钟级正向 KL 代理，并对候选做长文本截断/死循环体检与 on-policy scale 蒸馏。在 4 个推理模型上相对最强公开配方平均提升 0.9（W4A16）、1.4（W4A8）、2.2（W3A16）个百分点，320B GLM-5.3-Flash NVFP4 恢复 FP8 精度的 98.3%，全部产物运行在现有内核且零推理开销。方法细节、推理底层模型与评估指标见[阅读与理解笔记](papers/2611.23388v1-阅读笔记.md)。

## 切换成本讨论中用到的补充对照

- **Pretraining Large Language Models with NVFP4**（NVIDIA，2025）。附录 D 考察训练后期提高前向计算精度能否缩小质量差，低精度基线使用 NVFP4。适合参考如何区分前向与反向对质量的影响。[附录 D](https://arxiv.org/html/2509.25149#A4)
- **Arcee Trinity Large Technical Report**（2026）。处理训练失稳时，MXFP8 回退到 BF16 与多项稳定性改动同时实施，因此单凭这次恢复无法归因到精度。[第 6 节](https://arxiv.org/html/2602.17004#S6)
- **CarbonGearRL: Precision-Elastic, Carbon-Aware Scheduling for Foundation-Model Training**。工作坊论文报告了预建 CUDA Graph 后的集群热切换时间。具体卡型与计时协议披露有限，对 L4 单卡只能提出待测问题。[第 4 节](https://openreview.net/pdf?id=WRSveTJRtG#page=4)
- **Curvature-aware dynamic precision approach for physics-informed neural networks**（Neurocomputing，2026）。附录 K 将精度切换与曲率监测分别计时。实验对象是 V100 上的物理信息神经网络，在 FP32 与 FP64 之间切换。可复用其计时设计。[附录 K](https://edepot.wur.nl/721703#page=23)
- **Campo: Cost-Aware Performance Optimization for Mixed-Precision Neural Network Training**（USENIX ATC 2022）。测量不同形状算子的 FP16 转换开销，说明将转换计入总耗时后会改变算子选择。观测单位是算子调用。[第 2 节](https://www.usenix.org/system/files/atc22-he.pdf#page=4)
- **Multi-Precision Policy Enforced Training (MuPPET): A Precision-Switching Strategy for Quantised Fixed-Point Training of CNNs**（Rajagopal 等，ICML 2020）。在卷积网络训练中按策略提升定点精度，低精度端到端时间使用性能模型估算。[第 4 节](https://proceedings.mlr.press/v119/rajagopal20a.html)
- **Schrödinger’s FP: Training Neural Networks with Dynamic Floating-Point Containers**（OpenReview 稿）。文中的 BitChop 根据训练损失调整尾数位数，速度收益来自所建模的加速器。可用于区分数据存储格式、计算精度和硬件计时。[原稿](https://openreview.net/pdf/73fef10b7574c05a01a5bced3ae821e9016d23a5.pdf#page=9)

## 与本项目最接近的公开实现

- **modded-nanoGPT**。在真实训练脚本里比较 MLP 上投影、下投影和反向精度，包含融合实现与配对运行记录。读论文之外，这组改动最适合和本地 nanoGPT 的投影逐项比对。[上、下投影初测](https://github.com/KellerJordan/modded-nanogpt/pull/306) · [融合与 BF16 反向](https://github.com/KellerJordan/modded-nanogpt/pull/342) · [后续 FP8 改动](https://github.com/KellerJordan/modded-nanogpt/pull/344)
- **NVIDIA Transformer Engine**。官方文档解释逐张量延迟缩放、转置和矩阵乘法基准，可用于核对一次求极值、多份布局和实际内核的关系。[延迟缩放](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/fp8_delayed_scaling/fp8_delayed_scaling.html) · [矩阵乘法基准](https://docs.nvidia.com/deeplearning/transformer-engine/examples/gemm_profiling/gemm_profiling.html)
- **TorchAO**。公开配方包含前向和输入梯度用 FP8、权重梯度保留高精度的对照，可参考其形状扫描与整步吞吐。[训练配方及基准](https://docs.pytorch.org/ao/stable/workflows/training.html)
