# 现役可复用 Python 模块（`src/`）

本目录存放现役课题（**低精度推理时改进效率**）可复用的 Python 模块。已归档训练课题的实验代码位于 [archive/experiments/](../archive/README.md)。

## 模块清单

- [src/qwen_w8/evaluate_w8.py](qwen_w8/evaluate_w8.py)：在 Apple GPU / CPU 上对 `Qwen2.5-0.5B` 执行按输出通道 INT8 权重量化（注意力投影、MLP 投影或全量投影）并在 WikiText-2 raw 上评测困惑度与显存/缓冲区占用。
  - **根目录兼容入口**：[evaluate_w8.py](../evaluate_w8.py) 保留为薄转发层（re-export `src.qwen_w8.evaluate_w8`），供既有命令与历史引用直接调用，新增调用请优先使用 `python3 -m src.qwen_w8.evaluate_w8`。
