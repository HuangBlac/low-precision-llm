# 河套内网 GPU 离线迁移与运行指南

适用于**无外网权限的河套内网 GPU 节点**（需 Ampere / Ada / Hopper 架构，如 A100 / L4 / 4090，支持原生 BF16 与 vLLM Marlin / Humming 内核）。核心思路：在外网机打包“仓库 + 离线双环境 + 模型与数据快照”，导入内网后全程离线运行。

---

## 一、外网机打包（准备离线迁移包）

在已备好缓存的 Mac（或有缓存的外网跳板机）的项目仓库根目录执行，将以下 4 项打成单个目录或压缩包：

```bash
bundle=~/Desktop/hetao-overthinking-bundle
mkdir -p "$bundle"

# 1. 复制现役代码仓库（不含大体积历史结果）
mkdir -p "$bundle/low-precision-llm"
rsync -a --exclude=.git --exclude=results --exclude=outputs --exclude=.venv ./ "$bundle/low-precision-llm/"

# 2. 复制离线双环境发布包（约 4.54 GB，使用 -aH 保留硬链接）
rsync -aH ~/.local/share/gpu-env/releases/reasoning-infer-v1 "$bundle/"
rsync -aH ~/.local/share/gpu-env/releases/reasoning-quant-v1 "$bundle/"

# 3. 复制固定修订的模型与数据集快照（约 8.07 GB）
rsync -aH ~/.local/share/low-precision-llm/releases/reasoning-a100-20261209/assets "$bundle/"

# 4. 如需走国内镜像重新拉取其他模型/数据集，可在外网机先用 hf-mirror 下载后一并放入 assets/
```

---

## 二、内网机导入与环境自检

将 `hetao-overthinking-bundle` 拷贝至河套内网节点（例如 `/data/hetao-overthinking-bundle`）后执行：

```bash
cd /data/hetao-overthinking-bundle
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

infer="$PWD/reasoning-infer-v1"
quant="$PWD/reasoning-quant-v1"
repo="$PWD/low-precision-llm"

# 1. 核对系统 glibc（需 >= 2.31）、GPU 算力（SM >= 8.0）与输入文件完整性
getconf GNU_LIBC_VERSION
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader
(cd assets && sha256sum -c manifest.sha256)

# 2. 离线预热双环境（不访问外网）
"$infer/gpu-env" warm "$infer"
"$quant/gpu-env" warm "$quant"

# 3. 验卡与原生 BF16 矩阵乘自检
for env_dir in "$infer" "$quant"; do
    "$env_dir/gpu-env" check "$env_dir" -- python -c \
        'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False); x=torch.eye(16, device="cuda", dtype=torch.bfloat16); assert (x@x)[0,0].item()==1; print(torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda)'
done
```

---

## 三、离线运行评测与结果导出

### 1. 4 题冒烟自检（约 2–3 分钟）

```bash
quant_python=$("$quant/gpu-env" run "$quant" --gpus none -- python -c 'import sys; print(sys.executable)')

common=(
    --model "$PWD/assets/Qwen3-4B" --model-revision 1cfa9a7208912126459214e8b04321603b3df60c
    --dataset-file "$PWD/assets/data/math500.jsonl" --dataset-revision 6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be
    --calibration-file "$PWD/assets/data/wikitext.parquet" --calibration-revision b08601e04326c79dfdd32d625aee71d232d685c3
    --seed 174438191 --skip-cot-calibration
)

# 24 GB 卡（L4/4090）建议 --max-num-seqs 16；40/80 GB 卡（A100）可用 32
"$infer/gpu-env" run "$infer" --workdir "$repo" -- python scripts/eval/run_vllm_overthinking.py \
    "${common[@]}" --quant-python "$quant_python" --max-num-seqs 16 --smoke \
    --groups bf16,w3a16_gptq --output-dir "$PWD/pilot"
```

### 2. 64 题全量对照（逐组落盘、支持断点续跑）

```bash
for g in bf16 w4a16_awq w4a16_gptq w3a16_gptq; do
    "$infer/gpu-env" run "$infer" --workdir "$repo" -- python scripts/eval/run_vllm_overthinking.py \
        "${common[@]}" --quant-python "$quant_python" --max-num-seqs 16 --num-problems 64 \
        --groups "$g" --output-dir "$PWD/full"
done

# 校验产物完整性
python3 "$repo/scripts/eval/verify_a100_run.py" "$PWD/full" 64 bf16 w4a16_awq w4a16_gptq w3a16_gptq
```

### 3. 导出结果回传本机

跑完后只需将 `$PWD/full/` 下的轻量结果文件（`summary.json`、`run_config.json`、`prompts.jsonl`、`predictions_*.jsonl`、`paired_failures.md`，约 `20–30 MB`）拷出内网，放入本机 `results/<YYYY-MM-DD>-hetao-<slug>/` 并运行 `python3 tools/step_review.py <summary.json>` 即可。
