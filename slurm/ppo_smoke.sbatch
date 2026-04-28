#!/usr/bin/env bash
#SBATCH --job-name=llm-ppo-smoke
#SBATCH --partition=large
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=/beegfs/home/screw3939/llm_sft_rl_framework/logs/slurm-%j.out
#SBATCH --error=/beegfs/home/screw3939/llm_sft_rl_framework/logs/slurm-%j.err

set -euo pipefail

ROOT="/beegfs/home/screw3939/llm_sft_rl_framework"
source "/beegfs/home/screw3939/miniforge3/etc/profile.d/conda.sh"
conda activate llm-sft-rl

cd "${ROOT}"
scripts/run_ppo_smoke.sh configs/ppo_smoke.yaml
