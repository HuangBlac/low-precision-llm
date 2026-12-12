# 现役可执行脚本（`scripts/`）

本目录存放现役课题（**低精度推理时改进效率**）的命令行评测与远端部署脚本。历史 ECO / 40M 归档部署脚本位于 [archive/deploy/](../archive/README.md)。

## 评测与校验（`scripts/eval/`）

- [run_vllm_overthinking.py](eval/run_vllm_overthinking.py)：在真实 vLLM 内核下执行 `Qwen3-4B` MATH-500 五组对照（`bf16`、`w4a16_gptq`、`w4a16_awq`、`w3a16_gptq`、`w3a16_gptq_cot`），支持隔离双环境离线量化、断点续跑、逐题落盘与 `paired_failures.md` 生成。
- [run_paired_close_probe.py](eval/run_paired_close_probe.py)：基于现有 `full/` 真实连续思考前缀执行同前缀 `natural` / `force_close` / `neutral_boundary` 配对干预；`--prepare-only` 在 CPU 上校验并生成 `prefix_manifest.jsonl`，正式运行输出 `paired_probe_results.jsonl` 与按前缀来源、干预、目标模型及 `Ready-to-Close` / `Need-More-Thinking` 分层的 `summary.json`。默认使用种子 `174438191`，强制闭合续写 `512` token；BF16 单次强制闭合与自然续写仅作 provisional 状态标定，多种子稳定性仍需阶段 0 扩题复核。
- [verify_a100_run.py](eval/verify_a100_run.py)：校验远端或回收的运行目录是否完整（核对 `run_config.json`、`prompts.jsonl` 哈希、逐题非空与重算 `summary.json` 指标一致）。
- [run_dec18_a.py](eval/run_dec18_a.py)：校验 `outputs/dec18-pilot/FROZEN.sha256` 后，以原生 Humming W3 续写 A 组三个前缀条件；12 题 × 3 条件 × 2 种子，最多 16,384 新 token，追加续传。
- [run_dec18_b.py](eval/run_dec18_b.py)：以反量化 HF eager W3 执行 B 组原 W3、同 W3 第 16 层残差回写和 BF16 残差置换；干预仅覆盖 prefill 真实前缀位置，续写使用各组 prefill KV，最多 256 新 token。
- [verify_dec18_outputs.py](eval/verify_dec18_outputs.py)：只校验 A/B 覆盖、冻结哈希、token 计数、停止原因、上下文与 B 自回写一致性，不作研究评分。

智星云实例查询、SSH 验证与结果回收使用 [A100 运维手册的 MCP 入口](../docs/ops/A100.md#codex-的统一智星云入口)，离线部署和执行使用 [gpu-launch](../tools/gpu-launch)。

配对探针本地入口：

```bash
# CPU：默认在 results/<YYYY-MM-DD>-paired-close-probe/ 写准备产物
python3 scripts/eval/run_paired_close_probe.py --prepare-only

# GPU：复用同一准备目录中的 manifest，正式运行三组干预
python3 scripts/eval/run_paired_close_probe.py --output-dir results/<YYYY-MM-DD>-paired-close-probe

# 少量代表题 smoke（默认 2 题，仍覆盖两类核心配对组）
python3 scripts/eval/run_paired_close_probe.py --prepare-only --smoke --output-dir /tmp/paired-close-smoke

# CPU 单元测试
python3 -m unittest discover -s tests -v
```

## 远端部署与启动（`scripts/deploy/`）

- [setup_colab.sh](deploy/setup_colab.sh)：在 Colab GPU（L4）上用 `uv` 一键构建隔离双环境（`infer`：`vllm==0.34.0` + `humming-kernels==0.1.19` + `math-verify`；`quant`：`llmcompressor==0.15.0`），可重复执行以校验/复用环境。
- [start-a100](deploy/start-a100)：历史 ECO 基线专用的 Docker 镜像与 C4 输入包启动入口（用法：`start-a100 RELEASE_DIRECTORY OUTPUT_PARENT`）。
- [run-dec18-pilot](deploy/run-dec18-pilot)：在已预部署 `/root/lp-workspace` 的 A100 上依次执行 B、A 和技术校验，原始结果写入当次运行目录。
