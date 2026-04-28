# LLM SFT + RL Framework 工作筆記

本文件用來記錄我們對框架的討論、決策、環境觀察與後續工作結論。每次重要變更後都應更新，讓未來工作可以接續。

## 2026-04-26 初始設定

### 使用者需求

使用者希望建立一個對 LLM 進行 SFT 加 RL 的框架。初步工作順序為：

1. 在家目錄中建立此框架的專用資料夾，未來相關檔案都放入其中並整理好。
2. 針對框架建立一份建構規劃與一份討論/結論筆記，兩份皆以 Markdown 保存，確保未來工作一致且可接續。

### 已完成

- 已讀取 `/beegfs/home/screw3939/agent_handoff/README.md`。
- 已建立工作根目錄：`/beegfs/home/screw3939/llm_sft_rl_framework`。
- 已建立初始子目錄：
  - `docs`
  - `notes`
  - `configs`
  - `scripts`
  - `src`
  - `data`
  - `models`
  - `outputs`
  - `logs`
  - `env`
  - `containers`
  - `experiments`
  - `slurm`
- 已建立建構規劃：`docs/BUILD_PLAN.md`。
- 已建立工作筆記：`notes/WORK_LOG.md`。

### 環境觀察

- Home 在 BeeGFS：`/beegfs/home/screw3939`。
- 登入節點：`quantum.nchc.org.tw`。
- 可用 Slurm 指令包含 `sbatch`、`srun`、`sinfo`、`squeue`。
- Slurm 查詢顯示 DGX101-DGX111 多為 8x V100 節點。
- 節點資源大致為 80 CPU、512GB RAM、8x Tesla V100。
- 必須注意：Slurm idle 不等於真的空閒，跑訓練前需用 `~/cluster_node_tools/check_dgx_nodes.sh` 做實際節點檢查。
- 非互動 shell 中 `python`、`uv`、`conda` 不一定在 PATH。
- 互動 shell 中 Miniforge 可用：
  - `python`: `/beegfs/home/screw3939/miniforge3/bin/python`
  - `pip`: `/beegfs/home/screw3939/miniforge3/bin/pip`
  - `uv`: `/beegfs/home/screw3939/miniforge3/bin/uv`
  - `conda`: `/beegfs/home/screw3939/miniforge3/bin/conda`
  - `mamba`: `/beegfs/home/screw3939/miniforge3/bin/mamba`
- 互動 shell 中版本：
  - Python `3.12.12`
  - uv `0.9.14`
- conda env：
  - `base`
  - `cudaq-env`

### 從既有 LLM inference 工作得到的相關提醒

- 既有 `~/llm_inference` 工作曾以 Singularity-first 的方式驗證 vLLM/Gemma/TurboQuant。
- V100 16GB 可做 LLM inference 實驗，但記憶體非常接近上限。
- 對訓練框架而言，初期應避免 full fine-tune 大模型，優先做小模型 smoke test 與 LoRA/QLoRA。
- 若後續 RL 需要 rollout/inference server，可參考既有 `~/llm_inference_handoff` 的 runtime 設計與節點經驗。

### 初始決策

- 專案名稱與工作根目錄採用 `llm_sft_rl_framework`。
- 新框架所有檔案預設放在此工作根目錄內。
- 文件先放在：
  - `docs/BUILD_PLAN.md`
  - `notes/WORK_LOG.md`
- 訓練框架初期以 SFT 最小閉環為主，RL 作為第二階段擴充。
- 初期方法偏向 PEFT/LoRA/QLoRA，以符合 V100 16GB 的現實限制。
- 所有大型安裝、下載、GPU 訓練或長時間 job 前需先確認。

### 待下次開始前檢查

1. 讀取 `docs/BUILD_PLAN.md`。
2. 讀取本文件最新段落。
3. 若要跑 GPU，先執行節點檢查工具。
4. 若要建立環境，先確認使用 host env、uv/conda，或 Singularity container。

## 待補討論題目

- 第一個 smoke test 模型。
- 第一個範例資料集格式。
- SFT trainer 是否直接用 TRL `SFTTrainer`，或先用 `transformers.Trainer` 加 PEFT。
- RL 第一階段要先做 DPO/ORPO/KTO 還是 PPO/GRPO。
- 是否需要將資料與模型 cache 拆到節點本地暫存以降低 BeeGFS 壓力。

## 2026-04-26 使用者回覆尚未決定事項

### 使用者決策

- 模型/資料集：目前只是建立框架，因此先使用小模型與小資料集做完整流程建立和測試。
- 環境：使用 conda/uv；若非必要，不使用容器。
- RL 方法：先使用 PPO。
- 使用者希望了解「沿用 TRL」與「抽象出自己的 trainer adapter」的差異。

### 更新後技術判斷

- 建議第一版不要挑大模型，先建立完整 SFT -> reward -> PPO -> eval -> checkpoint 流程。
- 模型候選：
  - `sshleifer/tiny-gpt2`：極小，只適合驗證程式能跑。
  - `HuggingFaceTB/SmolLM2-135M`：較適合作為第一個小型 causal LM 測試模型。
  - 若後續需要中文能力，再挑 0.5B 等級、V100 友善的模型。
- 資料集候選：
  - 專案內自建小型 JSONL，最適合初期 deterministic smoke test。
  - TRL/Hugging Face 範例資料集，適合確認與 TRL trainer 的格式相容。
- 框架路線採折衷：核心 trainer 使用 Hugging Face TRL，但本專案建立薄 adapter 與自己的 config/CLI，避免未來完全綁死於 TRL API。

### TRL 與 Trainer Adapter 差異說明

- 直接使用 TRL：程式主要呼叫 `SFTTrainer`、`PPOTrainer` 等現成 trainer。優點是建立速度快、文件與範例多；缺點是如果 TRL API 或資料格式改版，本專案受影響較直接。
- 自己建立 trainer adapter：在本專案中定義 `run_sft(config)`、`run_ppo(config)` 等穩定入口，內部第一版仍呼叫 TRL。優點是保留替換 trainer 或調整流程的空間；缺點是需要多維護一層封裝。
- 目前決策：採薄 adapter，不重造 trainer 本身。

### 文件更新

- 已更新 `docs/BUILD_PLAN.md`：
  - 將環境主路線改為 conda/uv。
  - 將 RL 第一階段改為 PPO。
  - 補上小模型/小資料集候選。
  - 補上 TRL 與 trainer adapter 的說明。

## 2026-04-26 使用者確認模型、資料與儲存策略

### 使用者決策

- 模型與資料不需要放在 BeeGFS 以外的節點本地暫存，直接放在已建立的專案目錄中即可；該空間在每個節點都是共用的。
- 第一個正式 smoke-test 組合採 `HuggingFaceTB/SmolLM2-135M + TRL/Hugging Face 範例資料集`。
- 理由：模型足夠小，可確認框架可行性；資料集格式較接近官方搭配，未來擴展到其他自訂模型訓練時可直接參考。

### 更新後決策

- `HuggingFaceTB/SmolLM2-135M` 作為第一個正式 SFT/PPO 框架驗證模型。
- TRL/Hugging Face 範例資料集或同格式子集作為第一個正式資料格式基準。
- `sshleifer/tiny-gpt2` 保留為超小除錯備援。
- 模型、資料、adapter、checkpoint、logs 預設都保存在 `~/llm_sft_rl_framework` 底下。

### 尚待決定

- 第一個 TRL/Hugging Face 範例資料集的具體名稱與欄位映射。
- SFT 與 PPO smoke test 的最小步數、batch size、checkpoint 保留策略。

## 2026-04-26 使用者確認資料集與 Smoke Test 參數

### 使用者決策

使用者同意採用先前建議：

- SFT smoke test 使用 `trl-lib/Capybara` 小 subset。
- PPO smoke test 使用 `trl-internal-testing/descriptiveness-sentiment-trl-style` 小 subset。
- SFT/PPO 皆採非常小的訓練步數與 batch size，目標是驗證完整管線可跑完，而不是訓練出高能力模型。

### 固定決策

- SFT 內部標準資料格式：`{"prompt": "...", "completion": "..."}`，或將 `messages` 預處理成固定 `text`。
- PPO 內部標準資料格式：`{"prompt": "..."}`。
- SFT smoke test：
  - model：`HuggingFaceTB/SmolLM2-135M`
  - train examples：`256` 或 `512`
  - eval examples：`32` 或 `64`
  - max sequence length：`512`
  - method：LoRA
  - per-device batch size：`1` 或 `2`
  - gradient accumulation：`8`
  - max steps：`20`
  - precision：`fp16`
  - checkpoint：只保留最後 1-2 個
- PPO smoke test：
  - starting policy：SFT smoke test 輸出的 adapter/model
  - prompt examples：`64` 或 `128`
  - response length：`32`
  - PPO epochs：`1`
  - minibatches：`1`
  - batch size：`1` 或 `2`
  - learning rate：`3e-6`
  - reward：第一版使用 dummy/rule-based reward
  - checkpoint：只存 final checkpoint，加上 metrics/config
- Run layout：
  - `outputs/runs/sft_smoke/YYYYMMDD_HHMMSS/`
  - `outputs/runs/ppo_smoke/YYYYMMDD_HHMMSS/`

### 下一步

- 建立 conda/uv 環境規格。
- 建立 config YAML。
- 建立資料載入/欄位映射 dry-run。
- 建立 SFT 與 PPO trainer adapter。

## 2026-04-26 實作骨架建立

### 已新增檔案

- `README.md`
- `pyproject.toml`
- `env/environment.yml`
- `env/requirements.txt`
- `configs/sft_smoke.yaml`
- `configs/ppo_smoke.yaml`
- `src/llm_sft_rl/`
- `scripts/dry_run_data.sh`
- `scripts/run_sft_smoke.sh`
- `scripts/run_ppo_smoke.sh`
- `slurm/sft_smoke.sbatch`
- `slurm/ppo_smoke.sbatch`

### 實作內容

- 建立 `llm_sft_rl` Python package。
- 建立 CLI：
  - `dry-run-data`
  - `run-sft`
  - `run-ppo`
- 建立 config loader、run directory helper、資料 normalization、簡單 length reward。
- 建立 SFT adapter，第一版使用 TRL `SFTTrainer`。
- 建立 PPO adapter，第一版使用 TRL `PPOTrainer` 與簡單 rule-based length reward。
- 將 requirements pin 到 `trl==0.12.0`，降低 PPO API 漂移風險。
- 建立 Slurm 範本，但尚未送出 job。

### 驗證

- Python source 已通過 `compileall` 語法編譯檢查。
- CLI `--help` 已可在未安裝專案依賴的 base Python 中顯示。
- 尚未建立 conda 環境。
- 尚未下載資料集或模型。
- 尚未執行 SFT/PPO 訓練。

### 下一步

- 取得使用者確認後建立 `llm-sft-rl` conda 環境。
- 使用 uv 安裝 `env/requirements.txt`。
- 執行 `scripts/dry_run_data.sh configs/sft_smoke.yaml`。
- 執行 `scripts/dry_run_data.sh configs/ppo_smoke.yaml`。
- 確認資料欄位後，再送 GPU SFT smoke test。

## 2026-04-26 環境建立與資料 Dry-Run

### 已完成

- 已建立 conda 環境：`/beegfs/home/screw3939/miniforge3/envs/llm-sft-rl`。
- 已用 uv 安裝 `env/requirements.txt`。
- 安裝版本重點：
  - Python `3.11.15`
  - PyTorch `2.5.1+cu124`
  - Transformers `4.47.1`
  - Datasets `3.6.0`
  - PEFT `0.13.2`
  - TRL `0.12.0`
- 登入節點上 `torch.cuda.is_available()` 為 `False`，符合預期；GPU smoke test 需在 compute node 執行。
- CLI `--help` 正常。
- SFT/PPO adapter import 正常。

### SFT Dry-Run 結果

- Config：`configs/sft_smoke.yaml`
- Model/tokenizer：`HuggingFaceTB/SmolLM2-135M`
- Dataset：`trl-lib/Capybara`
- Train subset：`256`
- Eval subset：`32`
- 欄位：`source`、`messages`、`num_turns`、`text`
- Train token length：
  - min `32`
  - mean `968.6`
  - p50 `839`
  - max `3714`
- Eval token length：
  - min `50`
  - mean `1049.44`
  - p50 `1083`
  - max `2578`
- 判斷：欄位映射可用；目前 `max_seq_length=512` 會截斷不少樣本，但 smoke test 可接受。

### PPO Dry-Run 結果

- Config：`configs/ppo_smoke.yaml`
- Dataset：`trl-internal-testing/descriptiveness-sentiment-trl-style`
- 原本 `split: train` 錯誤；實際 split 是 `descriptiveness` 與 `sentiment`。
- 已修正 config 為 `split: descriptiveness`。
- Prompt subset：`64`
- 欄位：`prompt`、`chosen`、`rejected`
- Prompt token length：
  - min `34`
  - mean `52.22`
  - p50 `53`
  - max `66`
- 判斷：PPO prompt 欄位映射可用，長度很適合 smoke test。

### 空間使用

- `llm-sft-rl` conda env：約 `5.8G`
- Hugging Face cache：約 `5.1G`
- 專案目錄本體：約 `80K`

### 下一步

- 跑 GPU 前先執行 `~/cluster_node_tools/check_dgx_nodes.sh`。
- 使用 Slurm 或直接 SSH 到合適 DGX node 後，執行第一個 SFT smoke test。

## 2026-04-28 SFT Smoke Test 與 Chat Template 修正

### 遠端執行結果

- 使用 `slurm/sft_smoke.sbatch` 送出 SFT smoke test。
- 第一次 job `83747` 失敗，錯誤為 TRL 在資料集中偵測到 `messages` 欄位後呼叫 `tokenizer.apply_chat_template()`，但 `HuggingFaceTB/SmolLM2-135M` tokenizer 沒有設定 `chat_template`。
- 第二次 job `83749` 在 `train_sft.py` 中臨時設定 `tokenizer.chat_template` 後完成。
- 完成 run：`outputs/runs/sft_smoke/20260428_091111_sft_smoke/`
- 訓練摘要：
  - max steps：`20`
  - final train loss：約 `1.9841`
  - eval loss step 10：約 `1.9985`
  - eval loss step 20：約 `1.9849`
  - final LoRA adapter 與 tokenizer 已保存於 `final/`

### 判斷

- `merges.txt` 中的 `Ġ` 是 GPT-2/byte-level BPE tokenizer 表示空白的常見字元，不是 merges 檔損壞。
- 真正不理想的是臨時 `chat_template` 被保存進 `final/tokenizer_config.json`，且 template 使用的 `<|role|>` 與 `<|end|>` 並非此 tokenizer 的正式 chat format。
- 根因是 SFT normalization 後仍保留原始 `messages` 欄位，導致 TRL `SFTTrainer` 優先把 dataset 當成 conversational format，而不是單純使用已產生的 `text` 欄位。

### 已修正

- 移除 `train_sft.py` 中的臨時 `tokenizer.chat_template`。
- 修改 `data.py`，SFT dataset 經 normalization 後只保留 `text` 欄位，PPO dataset 只保留 `prompt` 欄位。
- 下次重跑 SFT smoke test 時，TRL 應直接使用 `dataset_text_field="text"`，不再需要 chat template。

## 2026-04-28 SFT 修正後狀態與 PPO 下一步準備

### 目前狀態確認

- 已確認修正後 SFT run：`outputs/runs/sft_smoke/20260428_112148_sft_smoke/`。
- 該 run 在 `DGX108` 完成，`RUN_SUMMARY.md`、`final/adapter_model.safetensors`、`final/adapter_config.json` 均存在。
- `outputs/runs/sft_smoke/20260428_112148_sft_smoke/final/tokenizer_config.json` 中已無 `chat_template`。
- 舊 run `outputs/runs/sft_smoke/20260428_091111_sft_smoke/` 的 `tokenizer_config.json` 仍包含臨時 `chat_template`，不建議作為 PPO 起點。
- `logs/slurm-83751.out` 顯示修正後 SFT smoke test 成功：
  - final train loss：約 `1.9680`
  - eval loss step 10：約 `1.9614`
  - eval loss step 20：約 `1.9548`
  - train runtime：約 `54s`

### 發現的 PPO 問題

- 原本 `train_ppo.py` 使用舊版 TRL PPO API：`PPOTrainer(ppo_args, model, ref_model, tokenizer)`。
- 目前環境中的 `trl==0.12.0` 實際 `PPOTrainer` 需要新版 signature：`config`、`processing_class`、`policy`、`ref_policy`、`reward_model`、`train_dataset`、`value_model`。
- 原本 `configs/ppo_smoke.yaml` 有 `sft_adapter_path` 欄位，但 `train_ppo.py` 沒有使用，因此直接跑 PPO 會從 base model 開始，不符合 SFT -> PPO 流程。

### 已修正

- 更新 `configs/ppo_smoke.yaml`：
  - `sft_adapter_path` 指向 `outputs/runs/sft_smoke/20260428_112148_sft_smoke/final`。
  - PPO batch/epoch 欄位改成符合 `trl==0.12.0` 的名稱。
- 更新 `train_ppo.py`：
  - policy/ref_policy 皆載入 base model 並套用 SFT LoRA adapter。
  - policy adapter 以 `is_trainable=True` 載入。
  - ref_policy adapter 以 `is_trainable=False` 載入。
  - reward/value model 使用 `AutoModelForSequenceClassification(num_labels=1)` 建立 smoke-test 用 score head。
  - PPO dataset 會先 tokenize 成 `input_ids`/`attention_mask`。
  - 使用新版 `PPOTrainer(...).train()`。

### 驗證

- `python -m compileall src` 通過。
- PPO import 檢查通過。
- PPO dry-run 通過，`prompt` 欄位映射正常。
- 登入節點離線模型初始化檢查通過：
  - policy：`PeftModelForCausalLM`
  - ref_policy：`PeftModelForCausalLM`
  - reward_model：`LlamaForSequenceClassification`
  - value_model：`LlamaForSequenceClassification`
- reward/value 的 `score.weight` 是新初始化，這符合目前 smoke-test 目的，但不代表有真實獎勵品質。

### 建議下一步

1. 送出 `slurm/ppo_smoke.sbatch`，測試 PPO pipeline 是否能完整跑完。
2. 若 PPO smoke test 成功，補上 PPO run summary 與 checkpoint 檢查。
3. 若 PPO 在 V100 上 OOM，先把 `configs/ppo_smoke.yaml` 的 `total_episodes` 降到 `8` 或 `16`，並把 `response_length` 降到 `16`。
4. PPO pipeline 成功後，再決定是否需要建立一個真正的 reward model 訓練階段，取代目前的隨機 sequence-classification reward head。

## 2026-04-28 PPO Smoke Test 完成

### 執行

- 執行方式：`sbatch --nodelist=DGX104 slurm/ppo_smoke.sbatch`
- Slurm job：`83752`
- 節點：`DGX104`
- Run 目錄：`outputs/runs/ppo_smoke/20260428_114319_ppo_smoke/`
- 起點 SFT adapter：`outputs/runs/sft_smoke/20260428_112148_sft_smoke/final`

### 結果

- PPO smoke test 完成 `64/64` episodes。
- 已生成：
  - `RUN_SUMMARY.md`
  - `environment.json`
  - `config.yaml`
  - `checkpoints/checkpoint-64/`
  - `final/adapter_model.safetensors`
  - `final/adapter_config.json`
  - `final/tokenizer_config.json`
- PPO log 顯示訓練進入並完成 `===training policy===`。
- 主要最後幾筆指標包含：
  - episode `64`
  - epoch `1.0`
  - learning rate 約 `4.6875e-08`
  - `objective/kl` 約 `-0.00261`
  - `objective/rlhf_reward` 約 `3.2526`
  - `loss/value_avg` 約 `2.2263`

### Warning 與判斷

- `LlamaForSequenceClassification` 的 `score.weight` 是新初始化；這是預期內的 smoke-test reward/value head，尚不代表真實 reward model 品質。
- `val/ratio_var: nan` 來自 batch size 為 `1` 時 variance 自由度不足，屬於小批次 smoke test 的 warning，不是失敗。
- 沒有看到 OOM。
- 最後一次 `squeue` 查詢因 sandbox Slurm socket 權限失敗，但 job log 已完成至 `100%|64/64` 且 run summary/final checkpoint 已落盤。

### 現在狀態

- SFT smoke test 已完成。
- PPO smoke test 已完成。
- 最小 SFT -> PPO pipeline 已在 `SmolLM2-135M` 上跑通。

### 建議下一步

1. 建立一個真正可控的 reward model 或 rule-based reward adapter，取代目前隨機初始化的 sequence-classification reward head。
2. 將 PPO smoke test 的 logging/summary 改得更清楚，例如自動擷取最後 episode 指標到 `RUN_SUMMARY.md`。
3. 加一個簡單 inference/probe script，對 base model、SFT adapter、PPO adapter 做同 prompt 對照，確認 adapter 載入與生成流程。
4. 視需求把 smoke test 擴成較正式的 pipeline：data prepare -> SFT -> reward -> PPO -> eval。

## 2026-04-28 Inference Probe 建立與執行

### 已新增

- `configs/probe_smoke.yaml`
- `scripts/run_probe_smoke.sh`
- `src/llm_sft_rl/probe.py`
- CLI 子命令：`run-probe`

### Probe 設計

- 比較三個變體：
  - base：`HuggingFaceTB/SmolLM2-135M`
  - sft：base + `outputs/runs/sft_smoke/20260428_112148_sft_smoke/final`
  - ppo：base + `outputs/runs/ppo_smoke/20260428_114319_ppo_smoke/final`
- 使用 `local_files_only: true` 與 offline env，避免 probe 依賴網路。
- 目前 prompt 數量：`2`
- `max_new_tokens`: `48`
- `do_sample`: `false`

### 執行結果

- 指令：`scripts/run_probe_smoke.sh configs/probe_smoke.yaml`
- Run 目錄：`outputs/runs/probe/20260428_120042_probe_smoke/`
- 執行節點：`quantum.nchc.org.tw`
- 執行裝置：CPU
- 已生成：
  - `RUN_SUMMARY.md`
  - `environment.json`
  - `config.yaml`
  - `generations.json`
  - `GENERATIONS.md`

### 觀察

- base、SFT adapter、PPO adapter 三條推論路徑都能正常載入並生成文字。
- 在目前兩個短 prompt 上，SFT 與 PPO 輸出相同；這可以接受，因為 PPO 只是 64 episode smoke test，且 reward/value heads 仍是隨機初始化的 smoke-test heads。
- Probe 目前的結論是：adapter 載入與推論比較流程已接上，不代表模型品質已改善。

### 建議下一步

1. 改善 probe 報告格式，例如將三個變體按 prompt 並排呈現，方便肉眼比較。
2. 建立真正可控的 reward path：先選 rule-based reward 或訓練 reward model。
3. 把 smoke pipeline 串成一個可選步驟的 orchestrator：dry-run -> SFT -> PPO -> probe。

## 2026-04-28 專案使用指南文件

### 已新增

- `docs/PROJECT_USAGE_GUIDE.md`

### 內容

- 說明 `src/llm_sft_rl/` 中每個 Python 檔案的職責。
- 說明 `configs/sft_smoke.yaml`、`configs/ppo_smoke.yaml`、`configs/probe_smoke.yaml` 中各參數意義。
- 說明自訂 SFT/PPO 資料集建議格式。
- 說明自訂模型需要修改的 config 欄位。
- 特別記錄目前直接使用本地 JSONL 還需要小改 `data.py`，讓 `load_dataset()` 接受 `data_files`。
- 記錄目前 PPO reward/value heads 仍是 smoke-test 用隨機初始化 head，不代表真實 reward 品質。
