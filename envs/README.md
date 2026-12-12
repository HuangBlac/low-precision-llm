# 环境锁文件与硬件兼容性注册表（`envs/`）

本目录保存各实验与 GPU 架构对应的纯依赖锁文件（`.python-version`、`pyproject.toml`、`uv.lock`）及容器构建配方。**环境与脚本彻底解耦**：租机前在本机用 `gpu-env pack` 一次性打好离线发布包（存入 `~/.local/share/gpu-env/releases/`），开机后用 `tools/gpu-launch` 一条命令完成代码同步、离线恢复、硬件/算力自检并执行任意脚本。

## 现役与历史环境矩阵

| 配方目录 | 适用任务 | CUDA / PyTorch | 最低算力 (SM) | 最低系统 glibc | 对应本机发布包（`gpu-env list`） |
|---|---|---|---|---|---|
| `reasoning-overthinking-infer/` | vLLM + Marlin (W4) + Humming (W3) 推理评测 | CUDA 13.0 / PyTorch 2.14.0 | SM >= 8.0，需原生 BF16（A100 / L4 / 4090 / H100） | `2.31`（由 `llguidance` wheel 决定，`gpu-env` 自动识别） | `reasoning-infer-v1`（及历史 `reasoning-a100-infer-20261209`） |
| `reasoning-overthinking-quant/` | `llmcompressor` 离线 GPTQ / AWQ 量化校准 | CUDA 13.0 / PyTorch 2.14.0 | SM >= 8.0，需原生 BF16 | `2.28` | `reasoning-quant-v1`（及历史 `reasoning-a100-quant-20261209`） |
| `nanogpt-l4/` | nanoGPT BF16 / `torchao` FP8 训练 | CUDA 13.0 / PyTorch 2.14.1 | BF16 需 SM >= 8.0；FP8 需 SM >= 8.9（L4 / 4090 / H100） | `2.28`（或 Docker 镜像） | `nanogpt-l4-20261201` |
| `eco-a100/` | 归档：A100 显存与优化器状态评测 | CUDA 13.0 / PyTorch 2.14.1 | SM >= 8.0 | `2.28`（或 Docker 镜像） | `eco-a100-uv-20261201` / `eco-a100-20261201` |
| `eco-v100/` | 归档：Volta (V100) FP16 训练对照 | CUDA 11.8 / PyTorch 2.7.1+cu118 | SM >= 7.0（V100 / T4） | `2.28` | `eco-v100-uv-20261201` |

## 标准三步走：换脚本、换卡零运维

### 1. 租卡前（本机 CPU 离线打包，仅在锁文件变更时做一次）

`gpu-env pack --uv` 会自动扫描 `uv.lock` 中所有 Linux `x86_64` wheel 的最低 `manylinux` 标签（如需显式指定系统下限可传 `--glibc 2.35` 或在 `pyproject.toml` 写 `[tool.gpu-env] min-glibc = "2.35"`），复用 `~/.cache/gpu-env/wheels` 全局硬链接缓存，秒级生成自包含离线包：

```bash
gpu-env pack reasoning-infer-v1 --uv envs/reasoning-overthinking-infer
gpu-env pack reasoning-quant-v1 --uv envs/reasoning-overthinking-quant
gpu-env list
```

### 2. 任意 SSH 云主机（A100 / 4090 / H100 / 河套跳板）一键进入与切换脚本

智星云先用 [MCP 连接入口](../docs/ops/A100.md#codex-的统一智星云入口)定位当期实例并验证 SSH。下例使用已指向当期端点的 SSH 别名。首次同步环境和代码时加 `--sync-envs --sync-code`，后续替换 `--` 之后的执行命令即可。

```bash
# 首次同步代码 + 双环境 + 离线模型数据，验卡并跑 4 题冒烟（自动按显存选择 --max-num-seqs：A100=32，L4/4090=16）
tools/gpu-launch eco-a100 \
  --env infer=reasoning-infer-v1 --env quant=reasoning-quant-v1 \
  --sync-envs --sync-code \
  --sync-assets ~/.local/share/low-precision-llm/releases/reasoning-a100-20261209/assets \
  --min-sm 80 --require-bf16 --offline \
  -- python scripts/eval/run_vllm_overthinking.py \
     --model @ASSETS/Qwen3-4B --dataset-file @ASSETS/data/math500.jsonl \
     --calibration-file @ASSETS/data/wikitext.parquet --skip-cot-calibration --smoke --groups bf16,w3a16_gptq \
     --output-dir @ROOT/runs/pilot

# 换跑任意新脚本（无需重新传环境，OVERTHINKING_QUANT_PYTHON 与 GPU_MAX_SEQS 已自动注入）
tools/gpu-launch eco-a100 \
  --env infer=reasoning-infer-v1 --env quant=reasoning-quant-v1 \
  --sync-code --min-sm 80 --require-bf16 --offline \
  --pull runs/full:results/2026-12-09-new-exp \
  -- python scripts/eval/run_vllm_overthinking.py \
     --model @ASSETS/Qwen3-4B --dataset-file @ASSETS/data/math500.jsonl \
     --cot-dataset-file @ASSETS/data/math-lighteval-train.parquet --calibration-file @ASSETS/data/wikitext.parquet --num-problems 64 \
     --groups w4a16_gptq --output-dir @ROOT/runs/full
```

### 3. Colab 会话（L4 / A100）两种秒进方式

- **方式 A（有外网，极速锁文件安装）**：同步代码后在远端执行 `bash scripts/deploy/setup_colab.sh`，直接按仓库 `envs/reasoning-overthinking-{infer,quant}/uv.lock` 校验安装，与离线包版本 100% 一致。
- **方式 B（完全复用 `gpu-launch` 统一入口）**：加 `--colab` 即可对任意 Colab 会话名执行与 SSH 完全相同的命令：
  ```bash
  tools/gpu-launch SESSION_NAME --colab \
    --env infer=reasoning-infer-v1 --env quant=reasoning-quant-v1 \
    --sync-envs --sync-code --min-sm 80 --require-bf16 --offline \
    --sync-assets ~/.local/share/low-precision-llm/releases/reasoning-a100-20261209/assets \
    --pull runs/pilot:results/新实验目录 \
    -- python scripts/eval/run_vllm_overthinking.py --smoke --skip-cot-calibration \
       --groups bf16,w3a16_gptq --model @ASSETS/Qwen3-4B \
       --dataset-file @ASSETS/data/math500.jsonl --calibration-file @ASSETS/data/wikitext.parquet \
       --output-dir @ROOT/runs/pilot
  ```
