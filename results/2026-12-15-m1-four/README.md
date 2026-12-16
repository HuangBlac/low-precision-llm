# Qwen3-4B 四配方同权重评测

每个配方分别用同一份权重评分及解题。[汇总](metrics.json)含两组同位宽配对推断及六个点比较。[参考轨迹](generated.jsonl)在 16 道独立题上生成，含 128,634 个实际生成 ID。[逐题对照](behavior.csv)含 64 题四组结果，按题配对。[逐位置对照](positions.csv.gz)的 generated_step 从 1 开始，kl128 代表 BF16 Top-128 加尾项的正向 KL，kl_full 为全词表正向 KL，单位均为 nat/token。

| 配方 | 逐位置记录 | 逐题输出 |
|---|---|---|
| W4 AWQ | [KL](kl_awq.jsonl) | [64 题](predictions_w4a16_awq.jsonl) |
| W4 GPTQ | [KL](kl_gptq.jsonl) | [64 题](predictions_w4a16_gptq.jsonl) |
| W3 GPTQ 数学校准 | [KL](kl_cot.jsonl) | [64 题](predictions_w3a16_gptq_cot.jsonl) |
| W3 GPTQ WikiText | [KL](kl_wiki.jsonl) | [64 题](predictions_w3a16_gptq.jsonl) |

每条 KL 记录的 tokens、kl、full_kl 和诊断数组下标对齐。为兼容本轮先运行的 W4，W3 文件中 w4_logp、w4_top1、w4_tail 也表示被测量化模型，对应 W3 自身的分数。raw logits 未归档。解题使用单次采样。原 64 题历史行为不进入本表。

## 本地复核

在本目录下，将四份独立权重 ZIP 的路径设为 WEIGHTS，使用 Python 3.12 和 NumPy。每个模型的 SHA-256 清单与生成和评分完成标记绑定。程序会校验 ZIP 内部的每个文件及分数覆盖范围，重算统计，并拒绝覆盖已有结果。

```bash
shasum -a 256 -c SHA256SUMS
python3 scripts/eval/verify_m1_four.py . . "$WEIGHTS" /tmp/m1-four-recomputed.json
cmp metrics.json /tmp/m1-four-recomputed.json
```

input 保存 W4 与 BF16 实际入口和测量输入，extension 保存 W3 使用的扩展版入口和补充协议。scripts/eval 下的代码是收尾时的复核快照。ops 及 logs 记录执行顺序、环境和阶段信息。详细解释见[阶段报告](../../docs/experiment-results/17-M1-four.md)。
