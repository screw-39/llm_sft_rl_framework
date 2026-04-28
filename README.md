# LLM SFT + RL Framework

工作根目錄：`/beegfs/home/screw3939/llm_sft_rl_framework`

本專案用來建立可接續的 LLM SFT + PPO smoke-test 框架。第一階段目標是跑通小模型、小資料集、短步數的完整流程，而不是訓練高能力模型。

## Current Defaults

- Model：`HuggingFaceTB/SmolLM2-135M`
- SFT dataset：`trl-lib/Capybara`
- PPO dataset：`trl-internal-testing/descriptiveness-sentiment-trl-style`，`descriptiveness` split
- Trainer core：Hugging Face TRL
- Environment：conda/uv，非必要不使用容器
- Output root：`outputs/runs/`

## Files

- `docs/BUILD_PLAN.md`：建構規劃與決策
- `docs/PROJECT_USAGE_GUIDE.md`：Python 檔案、config 參數與自訂模型/資料接入說明
- `notes/WORK_LOG.md`：工作紀錄
- `env/environment.yml`：conda 環境規格
- `env/requirements.txt`：pip/uv 套件規格
- `configs/sft_smoke.yaml`：SFT smoke-test 設定
- `configs/ppo_smoke.yaml`：PPO smoke-test 設定
- `scripts/dry_run_data.sh`：資料與 tokenizer dry-run
- `scripts/run_sft_smoke.sh`：SFT smoke test 入口
- `scripts/run_ppo_smoke.sh`：PPO smoke test 入口
- `scripts/run_probe_smoke.sh`：base/SFT/PPO adapter 推論比較入口
- `slurm/sft_smoke.sbatch`：SFT Slurm 範本

## Local Commands

建立環境：

```bash
cd /beegfs/home/screw3939/llm_sft_rl_framework
conda env create -f env/environment.yml
conda activate llm-sft-rl
uv pip install -r env/requirements.txt
```

目前 `llm-sft-rl` 環境已建立於 `/beegfs/home/screw3939/miniforge3/envs/llm-sft-rl`。

資料 dry-run：

```bash
scripts/dry_run_data.sh configs/sft_smoke.yaml
scripts/dry_run_data.sh configs/ppo_smoke.yaml
```

SFT smoke test：

```bash
scripts/run_sft_smoke.sh configs/sft_smoke.yaml
```

PPO smoke test：

```bash
scripts/run_ppo_smoke.sh configs/ppo_smoke.yaml
```

Inference probe：

```bash
scripts/run_probe_smoke.sh configs/probe_smoke.yaml
```

真正使用 GPU 前，先檢查節點：

```bash
~/cluster_node_tools/check_dgx_nodes.sh
```
