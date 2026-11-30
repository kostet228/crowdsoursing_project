#!/usr/bin/env bash
#SBATCH --job-name=butterfly-qwen
#SBATCH --partition=gpu
#SBATCH --nodelist=midas
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=results/qwen-%j.log
set -euo pipefail
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python=.venv/bin/python
manifest=data/contest/dataset.jsonl
out=results/contest/final
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$python" -u predict.py qwen3_vl_2b "$manifest" data/contest/images "$out" \
    --configs configs/qwen_inference.json --retries 0
mkdir -p output/contest
"$python" -u evaluate.py export-exam "$manifest" "$out/qwen3_vl_2b.jsonl" \
    output/contest/submission_qwen.jsonl data/golden_set_400.jsonl \
    --template data/contest/submission-template.jsonl
