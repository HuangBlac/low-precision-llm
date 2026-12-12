# 430M 联合压缩对照

2026 年 12 月 1 日归档。先导实验未观察到预设的直接写回损失，本目录保留当时的实验设计和实现。[归档依据](../../docs/closed/2026-12-01-低精度研究候选.md)

用同一张 V100、同一训练配方和随机种子，比较量化主权重与压缩 AdamW 状态对收敛的共同影响。A、C、F 的基准是 sakiko 的 430M、640 步 FP16 计算配方。判定依据为第 384、512、640 步 E4M3 验证负对数似然的均值。

| 分支 | 投影主权重 | 一阶矩 | 二阶矩 |
|---|---|---|---|
| B | FP32 | 每 256 个坐标做非对称 INT8 编码 | 分组 FP32 |
| D | FP8 随机写回，ECO 反馈 | 反馈后按同样方式编码为 INT8 | 分组 FP32 |
| E | FP8 随机写回，ECO 反馈 | FP32 | 与 D 相同 |

Q 和 K 的二阶矩按注意力头分组，V 共用一个矩阵级二阶矩，输出投影和前馈层按输出行分组。一阶矩在每个矩阵内按展平顺序划分成块。分组映射与逐坐标数值核验见[更新实现](projected_adamw.py)和[测试](test_projected_adamw.py)。[Q-Adam-mini 上游代码](https://github.com/LouisCroix/Q-Adam-mini/blob/4a561949d9032f37af49ab445df2e16600aad2d5/q_adam_mini_8bit.py)

从项目根目录执行下列 CPU 检查。包括三种学习率的独立标量参考、七类投影的分组、固定随机数下的修复分叉，以及小模型 B/D/E 更新和从第 7 步检查点恢复后对第 8 步的逐位核对。

```bash
PYTHONPATH=experiments:experiments/eco_v100 .venv/bin/python -B -m unittest -v \
  eco_followup.test_projected_adamw eco_followup.test_volta_model_step
```

[完整模型入口](run_volta.py)按分支运行，各分支从共同初始权重重新训练。它读取已完成的 A/C/F 配对结果，检查种子、实际 GPU、软件环境、训练代码摘要、输入数据哈希和先导实验质量门槛。正式三种子结论的条件见[项目方案](../../docs/proposals/主权重与优化器状态的单卡验证方案.md)。D 在首、中、末层的投影上固定采样，每 8 步记录逐块格距和普通坐标的归零情况，并保留第 512 步检查点。

下面的命令使用 Unix 时间戳指定本次运行的停止时刻。每个分支使用自己的输出目录。命令中的 DATA、PILOT、OUT 和 STOP_AT 分别指 C4 数据目录、同卡 A/C/F 的结果目录、分支输出目录和停止时间戳。

```bash
PYTHONPATH=experiments:experiments/eco_v100 python -B experiments/eco_followup/run_volta.py \
  D "$DATA" "$PILOT" "$OUT" --stop-at "$STOP_AT"
```

这套入口已通过 CPU 小模型核验。430M 的 B/D/E 真卡步速、显存峰值与验证损失须在正式运行时实测。
