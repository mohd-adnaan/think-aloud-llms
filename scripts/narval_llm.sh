#!/bin/bash
# LLM baseline on Narval (one A100, about 30 minutes for 27,136 prompts with Qwen2.5-7B-Instruct).
#
# Once, on a LOGIN node (compute nodes have no internet):
#   cd ~/scratch && git clone -b final-project https://github.com/mohd-adnaan/think-aloud-llms.git && cd think-aloud-llms
#   module load python/3.11 && virtualenv --no-download ~/hfenv && source ~/hfenv/bin/activate
#   pip install --no-index huggingface_hub
#   huggingface-cli download Qwen/Qwen2.5-7B-Instruct --local-dir ~/scratch/models/Qwen2.5-7B-Instruct
#   deactivate
# Find your allocation name with:  sacctmgr show associations user=$USER format=account%30
# then put it in --account below and submit from the repo folder:
#   sbatch scripts/narval_llm.sh
# When it finishes, commit data/llm/scores_qwen2-5-7b-instruct.csv (about 2 MB) and push.
#
#SBATCH --account=def-CHANGEME
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --job-name=llm24
#SBATCH --output=llm24-%j.out

set -euo pipefail
module load StdEnv/2023 python/3.11 cuda
virtualenv --no-download "$SLURM_TMPDIR/env"
source "$SLURM_TMPDIR/env/bin/activate"
pip install --no-index --upgrade pip
pip install --no-index torch transformers accelerate pandas numpy

cd "$SLURM_SUBMIT_DIR"
MODEL_DIR=${MODEL_DIR:-$HOME/scratch/models/Qwen2.5-7B-Instruct}
python -m src.baselines.llm_baseline score --model "$MODEL_DIR" --prompts data/llm/prompts.jsonl.gz \
       --out data/llm/scores_qwen2-5-7b-instruct.csv --batch 32
