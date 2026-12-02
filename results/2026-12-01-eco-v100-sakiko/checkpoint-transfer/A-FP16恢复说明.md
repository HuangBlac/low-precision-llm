# 恢复 A 第 640 步的 FP16 验证权重

先按 E4M3 恢复工具的说明，从第 384 步基础包及第 640 步 XOR 增量恢复 `A-step640-e4m3.pt`。将 `aux_fp16.py` 与 FP16 投影补丁放在同一目录，在支持 E4M3 类型的 PyTorch 环境中运行。

```bash
python aux_fp16.py recover A-step640-e4m3.pt A-step640-FP16-validation-projection-patch.zip A-step640-fp16.pt
```

补丁 SHA-256 为 `666691a76811969fbc2530a004ae655c51528a9aa3c35e47073f488245bc2b1f`。脚本还会逐张量校验恢复出的 FP16 投影。V100 使用恢复包在同一批 131,072 个目标词元上复现了训练记录中的 FP16 验证损失 6.095916271209717。E4M3 基础包和 FP16 补丁面向评估，继续 AdamW 训练还需要 FP32 主权重和优化器矩。
