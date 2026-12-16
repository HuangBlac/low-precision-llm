# Qwen3-4B 数学 W3 短分支诊断

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: run
- Origin Date: 2026-12-15T21:16:08+08:00
- Verification Status: UNVERIFIED
- Version Label: exp_result_v1

## 运行记录

实验 2026-12-15-onptq-signal 为冻结权重的推理分析，已完成，退出码 0，主进程计时 2,223.96 秒。单卡 A100 40 GB，在 /root/onptq 使用 reasoning-infer-v1。[事前协议](../../docs/experiment-plans/13-ONPTQ-signal.md) · [判读](../../docs/experiment-results/18-ONPTQ-signal.md) · [复核](audit.json)。已回收并用保存的数据复算，未独立重跑整轮推理。协议快照内的相对链接以原文目录为基准。

```bash
python scripts/eval/onptq_signal.py --root /root/onptq --out /root/onptq/run01
```

原始命令见 [ops/main.sh](ops/main.sh)，复跑须在全新目录准备同名输入和两份模型。模型放在 Qwen3-4B 和 w3a16_gptq_cot，分别按 input/model.sha256 和 input/cot.sha256 校验。新作业禁用既有输出目录。上传和监测辅助脚本依赖当次本机临时路径，无需用于复核。

| 文件 | 字节 | 内容 |
|---|---:|---|
| [候选](run01/candidates.jsonl) | 344441 | 64 题，1,024 处，含每步 JS |
| [配对](run01/selection.jsonl) | 47194 | 长续写前固定的 64 对位置 |
| [逐支输出](run01/branches.jsonl) | 15207721 | 256 条解答、词元及判分 |
| [汇总](run01/metrics.json) | 889 | 高分处分歧 11/64，低分处 14/64 |

[逐题对照](paired.csv)由 paired.py 导出。R 指 BF16 首选，C 指另一候选。mismatch 为 1 时 C 是 W3 首选。flip 为 1 表示两支中恰有一支正确完整交付。failed_stop 指自然结束但未通过，unclosed 和 post_close 为思考闭合前、后触顶。

## 不租卡复核

使用 Python 3.12、NumPy、PyTorch、Transformers 5.21.0 和 math-verify 0.9.0（antlr4 4.13.2）。在本目录运行以下命令，TOKENIZER 指向原版 Qwen3-4B 分词器。校验不写入归档目录。

```bash
shasum -a 256 -c SHA256SUMS
python scripts/eval/verify_onptq_signal.py . run01 "${TOKENIZER:?指定本地分词器}" | cmp - audit.json
python paired.py | cmp - paired.csv
```

[传输](ops/upload.log)从 20:37:45 至约 21:16。另有 [37 个 BF16 分片](ops/direct.log)由 Qwen 官方 ModelScope 仓库直读，按本机 SHA-256 核对。环境预热及检查与传输重叠，[预热日志](warm.log)中两次环境准备耗时 59.89、7.45 秒。首次本地等待传输的计时先结束，继续等待，实际实验只启动一次。[进程监测](ops/monitor.log) · [执行日志](launch.log) · [主进程及哈希](run01/done.json)。没有触发运行超时或缺支。自动判题对英文年级的格式敏感，详见阶段报告。

[平台账单](billing.json)显示租金 8.0156 元，退款 4.5012 元，临时盘 0.0014 元，当前合计 3.5158 元。带宽调至 256 Mbps，报价每小时 0.672 元，平台限制 24 小时内降档，释放后查询的带宽账单为 0。实例和保留盘均已释放。未在归档中保存连接凭据。
