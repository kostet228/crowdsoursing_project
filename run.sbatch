#!/usr/bin/env bash
#SBATCH --job-name=butterfly4-models
#SBATCH --partition=gpu
#SBATCH --nodelist=midas
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:15:00
#SBATCH --output=results/models-%j.log
set -euo pipefail
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python=.venv/bin/python
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
for name in dino owlv2 qwen; do
  "$python" -u predict.py "$name" data/team_images.jsonl data/images results/team
done
"$python" -u evaluate.py report data/golden_set_400.jsonl results/team results
if [[ -f data/negative_images.jsonl && -f results/negative-download.complete ]]; then
  for name in dino owlv2 qwen; do
    "$python" -u predict.py "$name" data/negative_images.jsonl data/negative_images results/negative
  done
  "$python" -u evaluate.py report data/golden_set_400.jsonl results/team results \
    --negative-gold data/negative_gold.jsonl --negative-runs results/negative
fi
