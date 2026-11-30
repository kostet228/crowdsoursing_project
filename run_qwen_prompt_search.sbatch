#!/usr/bin/env bash
#SBATCH --job-name=butterfly-qwen-five
#SBATCH --partition=gpu
#SBATCH --nodelist=midas
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:15:00
#SBATCH --output=results/qwen_prompt_search/slurm-%j.log
set -euo pipefail
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python=.venv/bin/python
out=results/qwen_prompt_search
cfg=configs/qwen_prompts.json
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
for prompt in qwen_full_extent qwen_visual_evidence qwen_small_instances qwen_grounding qwen_zh; do
    printf 'BENCHMARK %s\n' "$prompt"
    "$python" -u predict.py "$prompt" data/qwen_prompt_benchmark.jsonl data "$out/benchmark" --configs "$cfg" --retries 0
    "$python" -u compare_qwen_prompts.py --partial
done
"$python" -u compare_qwen_prompts.py
winner=$("$python" -c 'import json; print(json.load(open("results/qwen_prompt_search/selection.json"))["winner"])')
printf 'EXAM %s\n' "$winner"
if [[ "$winner" == qwen ]]; then
    cp results/contest/validated_predictions.jsonl "$out/validated_predictions.jsonl"
else
    "$python" -u predict.py "$winner" data/contest/dataset.jsonl data/contest/images "$out/exam" --configs "$cfg"
    "$python" -u evaluate.py export-exam data/contest/dataset.jsonl "$out/exam/$winner.jsonl" \
        "$out/validated_predictions.jsonl" data/golden_set_400.jsonl
fi
printf 'COMPLETE\n'
