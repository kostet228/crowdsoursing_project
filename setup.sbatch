#!/usr/bin/env bash
#SBATCH --job-name=butterfly4-setup
#SBATCH --cpus-per-task=6
#SBATCH --mem=10G
#SBATCH --time=00:45:00
#SBATCH --output=results/setup-%j.log
set -euo pipefail
export PATH="$PWD/.tools:$PATH"
uv venv --allow-existing --python python3 .venv
export HF_HUB_DISABLE_XET=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
uv pip install --python .venv/bin/python 'Pillow==11.3.0' 'huggingface-hub==0.36.0'

.venv/bin/python -u data_sources.py data/team_images.jsonl data/images > results/download.log 2>&1 &
p_images=$!
if [[ -f data/negative_images.jsonl ]]; then
  ( .venv/bin/python -u data_sources.py data/negative_images.jsonl data/negative_images && touch results/negative-download.complete ) > results/negative-download.log 2>&1 &
  p_negatives=$!
fi
.venv/bin/python -u prepare_models.py > results/weights.log 2>&1 &
p_weights=$!
uv pip install --python .venv/bin/python 'torch==2.8.0' 'torchvision==0.23.0' --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv/bin/python -r requirements.txt
wait "$p_images"
wait "$p_weights"
if [[ -n "${p_negatives:-}" ]]; then
  wait "$p_negatives" || echo "Supplementary images will need a retry"
fi
touch results/setup.complete
