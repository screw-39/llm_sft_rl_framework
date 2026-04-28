#!/usr/bin/env bash
set -euo pipefail

ROOT="/beegfs/home/screw3939/llm_sft_rl_framework"
CONFIG="${1:-configs/probe_smoke.yaml}"

cd "${ROOT}"
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
python -m llm_sft_rl.cli run-probe "${CONFIG}"
