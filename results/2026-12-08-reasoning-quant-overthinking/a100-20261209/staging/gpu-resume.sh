#!/usr/bin/env bash
set -Eeuo pipefail
cd /root/reasoning-a100-20261209
source staging/mirrors.env
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset VLLM_HUMMING_ONLINE_QUANT_CONFIG VLLM_HUMMING_INPUT_QUANT_CONFIG

record_stage() {
    printf '%s\t%s\n' "$(date -Is)" "$1" | tee -a staging/gpu-resume-timeline.tsv
}

on_exit() {
    code=$?
    printf '%s\t%s\n' "$(date -Is)" "$code" > staging/gpu-resume-exit.next
    mv staging/gpu-resume-exit.next staging/gpu-resume-exit.tsv
    exit "$code"
}

exec 9>staging/gpu-session.lock
flock -n 9
trap on_exit EXIT
test -s staging/prepared-at.txt
test "$(findmnt -n -o UUID /)" = "$(cat staging/filesystem-uuid.txt)"
sha256sum -c staging/prepared.sha256

record_stage verifying_gpu
nvidia-smi --query-gpu=name,memory.total,uuid,driver_version --format=csv,noheader,nounits | tee staging/a100-device.csv
awk -F, 'NR==1 && $1=="NVIDIA A100-SXM4-40GB" && $2>38000 && $2<42000 {good=1} END{exit !(good && NR==1)}' staging/a100-device.csv
free -h
df -h .

infer_python=$(cat staging/infer-python.path)
quant_python=$(cat staging/quant-python.path)
test -x "$infer_python" && test -x "$quant_python"
export PATH="$(dirname "$infer_python"):$PATH"
export VIRTUAL_ENV="$(dirname "$(dirname "$infer_python")")"
for interpreter in "$infer_python" "$quant_python"; do
    "$interpreter" -c 'import torch; assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (8, 0) and torch.cuda.is_bf16_supported(including_emulation=False); matrix=torch.eye(16,device="cuda",dtype=torch.bfloat16); assert (matrix@matrix)[0,0].item()==1; print(torch.cuda.get_device_name(0),torch.__version__,torch.version.cuda)'
done

common=(
    --model "$PWD/assets/Qwen3-4B" --model-revision 1cfa9a7208912126459214e8b04321603b3df60c
    --dataset-file "$PWD/assets/data/math500.jsonl" --dataset-revision 6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be
    --calibration-file "$PWD/assets/data/wikitext.parquet" --calibration-revision b08601e04326c79dfdd32d625aee71d232d685c3
    --max-num-seqs 32 --seed 174438191 --skip-cot-calibration --quant-python "$quant_python"
)
run_experiment() {
    "$infer_python" -u run_vllm_overthinking.py "${common[@]}" "$@"
}

groups=(bf16 w3a16_gptq)
python3 verify_a100_run.py full 64 "${groups[@]}"
for group in w4a16_gptq w4a16_awq w3a16_gptq_cot; do
    record_stage "${group}_start"
    run_experiment --num-problems 64 --groups "$group" --output-dir "$PWD/full"
    groups+=("$group")
    python3 verify_a100_run.py full 64 "${groups[@]}"
    record_stage "${group}_complete"
done
