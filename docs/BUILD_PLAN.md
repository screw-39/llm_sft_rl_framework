# LLM SFT + RL Framework 建構規劃

建立日期：2026-04-26  
工作根目錄：`/beegfs/home/screw3939/llm_sft_rl_framework`

## 目標

建立一個可在本主機/叢集環境中持續演進的 LLM 訓練框架，先支援 SFT，再擴充到 RL。框架需保持可重現、可中斷續接、可追蹤實驗，並避免污染家目錄中的其他專案。

## 已知主機環境

- Home：`/beegfs/home/screw3939`，位於 BeeGFS。
- 登入節點：`quantum.nchc.org.tw`。
- Shell：`bash`。
- Slurm 可用：`sbatch`、`srun`、`sinfo`、`squeue`、`scontrol`。
- 可見 partition：`nchc`、`large`、`jhub`。
- 可見 DGX 節點：`DGX101` 至 `DGX111`。
- Slurm 顯示 DGX 節點多為 `gpu:V100:8`、`80 CPU`、約 `512000 MB` memory。
- 重要限制：Slurm `IDLE` 不代表節點真的空閒，因為有人可能直接 SSH 到 compute node 執行工作。
- 節點檢查工具：`/beegfs/home/screw3939/cluster_node_tools/check_dgx_nodes.sh`。
- 互動 shell 中可用 Miniforge：`/beegfs/home/screw3939/miniforge3`。
- 互動 shell 中觀察到：Python `3.12.12`、uv `0.9.14`、conda env `base` 與 `cudaq-env`。
- 非互動 shell 目前不一定有 `python`、`uv`、`conda` 在 PATH；Slurm 腳本必須顯式初始化環境。
- 既有 LLM inference 專案顯示 Singularity-first 是可行路線，且 V100 16GB 記憶體非常緊，訓練框架應從小模型與參數效率方法開始。

## 專案目錄規劃

```text
llm_sft_rl_framework/
  docs/          # 架構、決策、規格文件
  notes/         # 工作筆記、會議/討論紀錄、日誌
  configs/       # 訓練、資料、模型、RL 方法設定
  scripts/       # 啟動、檢查、提交 Slurm、節點探測腳本
  src/           # 框架原始碼
  data/          # 小型範例資料與資料索引；大型資料不直接塞入 git
  models/        # 模型快取、adapter、tokenizer 指標或 symlink
  outputs/       # 訓練輸出、checkpoint、評估結果
  logs/          # Slurm/output/service logs
  env/           # 環境規格、lock files、安裝紀錄
  containers/    # Singularity/Apptainer 定義與 image notes
  experiments/   # 一次性實驗與分支驗證
  slurm/         # Slurm job templates
```

## 設計原則

1. 所有新檔案都放在 `~/llm_sft_rl_framework` 底下，除非使用者明確要求跨專案整合。
2. 初期以「可跑通最小閉環」為優先，不先追求大型模型 full fine-tune。
3. 訓練預設採 PEFT/LoRA/QLoRA 類方法，降低 V100 16GB 記憶體壓力。
4. SFT 與 RL 共用資料 schema、模型載入、logging、checkpoint 管線。
5. RL 階段先以 PPO 建立完整 pipeline；若後續發現算力或穩定性壓力過高，再補 DPO/ORPO/KTO 作為較省資源的替代路線。
6. 大型下載、安裝、實際 GPU 訓練、長時間 job 送出前，先向使用者確認。
7. 每個實驗都要留下 config、command、node、git/version、輸出位置與結論。

## 初始技術路線

### Stage 0：基礎骨架

- 建立 Python package 結構與 CLI 入口。
- 建立 `configs/` 中的 baseline YAML。
- 建立資料 schema：
  - SFT：`messages` 或 `prompt/completion`。
  - Preference/RL：`prompt`、`chosen`、`rejected`、可選 `reward`。
- 建立 dry-run 檢查：讀資料、tokenize、估算長度分佈、列印訓練摘要。

### Stage 1：SFT

- 使用 Hugging Face `transformers`、`datasets`、`accelerate`、`peft`、`trl`。
- 優先支援 LoRA/QLoRA。
- 輸出 adapter、訓練紀錄、eval metrics。
- 建立小模型 smoke test，確認 CPU/單 GPU/多 GPU 啟動流程。
- 暫定使用 TRL `SFTTrainer` 建立第一版 SFT，而不是從 `transformers.Trainer` 手刻訓練流程。

### Stage 2：RL 前置

- 建立 reward model 或 rule-based reward 介面。
- 支援 preference dataset 檢查與轉換。
- 建立離線評估流程，先不直接進行昂貴 RL。

### Stage 3：RL

- 優先用 PPO 建立第一版 RL pipeline，包含 policy、reference model、reward model 或 rule-based reward、rollout、KL 控制、checkpoint 與評估紀錄。
- PPO 比 DPO/ORPO/KTO 更接近典型 RLHF 流程，但也更吃記憶體、rollout 成本與除錯時間；第一版必須用小模型和小資料集。
- 若需要 rollout server，優先借鑑既有 `~/llm_inference` 的 Singularity/vLLM 經驗。

### Stage 4：HPC 整合

- 建立 Slurm templates。
- 建立 direct SSH node check workflow。
- 建立 job resume/restart 策略。
- 建立模型、資料、輸出清理與保留規則。

## 近期待辦

- [x] 建立 Python package 與 CLI 目錄。
- [x] 建立 conda/uv 環境規格初版。
- [x] 建立專用 conda 環境並安裝套件。
- [ ] 以 `HuggingFaceTB/SmolLM2-135M` 做 SFT smoke test。
- [x] 建立或引用 TRL/Hugging Face 範例格式的 SFT dataset config。
- [x] 建立 dry-run script。
- [x] 建立第一版 Slurm job template。
- [x] 補上實驗紀錄模板。
- [x] 建立 PPO smoke test config。
- [x] 實際執行資料 dry-run。
- [x] 完成 SFT smoke test。
- [x] 修正 SFT dataset normalization，避免 TRL 需要 chat template。
- [x] 更新 PPO adapter 以符合目前 `trl==0.12.0` API。
- [x] 執行 PPO smoke test。
- [x] 建立並執行 base/SFT/PPO inference probe。

## 已決策與暫定決策

- 第一個正式 smoke-test 模型採 `HuggingFaceTB/SmolLM2-135M`，用來建立完整流程，而不是追求模型能力。
- 第一個 SFT smoke-test 資料集採 `trl-lib/Capybara` 的小 subset。
- 第一個 PPO smoke-test 資料集採 `trl-internal-testing/descriptiveness-sentiment-trl-style` 的 `descriptiveness` split 小 subset。
- `sshleifer/tiny-gpt2` 保留為超小除錯備援，只在需要快速驗證程式路徑時使用。
- RL 主框架暫定使用 Hugging Face TRL；本專案只包一層薄的 config/CLI adapter。
- 第一版套件規格 pin `trl==0.12.0`，避免 PPO API 漂移讓 smoke test 不可重現。
- 主要環境管理方式採 conda/uv。若非必要，不使用容器。
- RL 第一階段採 PPO。
- 模型、資料、adapter、checkpoint、logs 預設都放在 `~/llm_sft_rl_framework` 底下；此專案目錄位於各節點共用空間，不先拆到節點本地暫存。
- 專案內部標準資料格式：
  - SFT：`{"prompt": "...", "completion": "..."}`，或由 `messages` 預處理成固定 `text`。
  - PPO：`{"prompt": "..."}`。

## Smoke Test 預設參數

### SFT Smoke Test

- Model：`HuggingFaceTB/SmolLM2-135M`
- Dataset：`trl-lib/Capybara` 小 subset
- Train examples：`256` 或 `512`
- Eval examples：`32` 或 `64`
- Max sequence length：`512`
- Method：LoRA
- Per-device batch size：`1` 或 `2`
- Gradient accumulation steps：`8`
- Max steps：`20`
- Precision：`fp16`，避免在 V100 上使用 `bf16`
- Checkpoint：只保留最後 1-2 個

### PPO Smoke Test

- Starting policy：SFT smoke test 輸出的 adapter/model
- Dataset：`trl-internal-testing/descriptiveness-sentiment-trl-style` 小 subset
- Prompt examples：`64` 或 `128`
- Response length：`32`
- PPO epochs：`1`
- Minibatches：`1`
- Batch size：`1` 或 `2`
- Learning rate：`3e-6`
- Reward：第一版使用 smoke-test sequence-classification reward head，先確認 PPO loop、logging、checkpoint 可工作；此 reward head 尚未代表真實獎勵品質
- Checkpoint：只存 final checkpoint，加上 metrics/config

### Run Layout

每次 run 固定保存 config、資料欄位映射摘要、command、log、metrics、checkpoint/adapters 與 `RUN_SUMMARY.md`。

```text
outputs/
  runs/
    sft_smoke/YYYYMMDD_HHMMSS/
    ppo_smoke/YYYYMMDD_HHMMSS/
    probe/YYYYMMDD_HHMMSS/
```

## Inference Probe

Probe 用於確認訓練產物不只會落盤，也能被正確載入並生成。第一版比較三個變體：

- base model
- base + SFT adapter
- base + PPO adapter

Probe 會保存：

- `RUN_SUMMARY.md`
- `environment.json`
- `config.yaml`
- `generations.json`
- `GENERATIONS.md`

## Trainer Adapter 說明

「直接沿用 TRL」代表我們的訓練程式主要呼叫 TRL 提供的 `SFTTrainer`、`PPOTrainer` 等現成 trainer。優點是快、文件多、和 Hugging Face 生態相容；缺點是如果 TRL API 改版，程式會跟著受影響。

「抽象出自己的 trainer adapter」代表我們不在所有地方直接呼叫 TRL，而是在 `src/` 裡建立自己的薄封裝，例如 `run_sft(config)`、`run_ppo(config)`。第一版內部仍可使用 TRL，但外部 config、CLI、log layout 維持我們自己的格式。這樣前期不重造輪子，後期若要換成別的 trainer 或修改 PPO 細節，也比較不會牽動整個專案。

本專案採折衷路線：第一版直接以 TRL 為核心，但從一開始建立薄 adapter，避免框架完全綁死在某個 trainer API 上。

## 尚未決定事項

- PPO 第一版 rule-based reward 的具體規則。
- 是否先在 CPU/登入節點做 dry-run，再送 GPU smoke test。

## 操作備忘

真正使用 GPU 前，先執行：

```bash
~/cluster_node_tools/check_dgx_nodes.sh
```

若使用 Slurm，腳本中必須顯式初始化 Python 環境，例如載入 Miniforge 或指定絕對路徑，不能假設非互動 shell 有 `python` 或 `uv`。
