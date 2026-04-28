#!/usr/bin/env bash
set -euo pipefail

ROOT="/beegfs/home/screw3939/llm_sft_rl_framework"
source "/beegfs/home/screw3939/miniforge3/etc/profile.d/conda.sh"
conda activate llm-sft-rl
CONFIG="${1:-configs/sft_smoke.yaml}"

cd "${ROOT}"
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"
/beegfs/home/screw3939/miniforge3/envs/llm-sft-rl/bin/python -m llm_sft_rl.cli run-sft "${CONFIG}"
