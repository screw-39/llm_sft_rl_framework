#!/usr/bin/env bash
set -euo pipefail

ROOT="/beegfs/home/screw3939/llm_sft_rl_framework"
CONFIG="${1:-configs/sft_smoke.yaml}"

cd "${ROOT}"
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"
python -m llm_sft_rl.cli dry-run-data "${CONFIG}"
