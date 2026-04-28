# Project Usage Guide

本文說明目前專案中各個 Python 檔案、YAML config 參數，以及如何接入自訂模型與自訂資料集。

目前框架已跑通的最小流程是：

```text
data dry-run -> SFT smoke test -> PPO smoke test -> inference probe
```

## 目錄與入口

主要原始碼在：

```text
src/llm_sft_rl/
```

主要設定檔在：

```text
configs/
```

主要執行腳本在：

```text
scripts/
```

目前 CLI 入口：

```bash
python -m llm_sft_rl.cli dry-run-data configs/sft_smoke.yaml
python -m llm_sft_rl.cli run-sft configs/sft_smoke.yaml
python -m llm_sft_rl.cli run-ppo configs/ppo_smoke.yaml
python -m llm_sft_rl.cli run-probe configs/probe_smoke.yaml
```

Shell wrapper：

```bash
scripts/dry_run_data.sh configs/sft_smoke.yaml
scripts/run_sft_smoke.sh configs/sft_smoke.yaml
scripts/run_ppo_smoke.sh configs/ppo_smoke.yaml
scripts/run_probe_smoke.sh configs/probe_smoke.yaml
```

## Python 檔案說明

### `__init__.py`

目前只定義 package version：

```python
__version__ = "0.1.0"
```

用途是讓 `llm_sft_rl` 成為可 import 的 Python package。

### `cli.py`

CLI 總入口。它做三件事：

1. 解析子命令。
2. 讀取 YAML config。
3. 呼叫對應功能。

目前子命令：

- `dry-run-data`：檢查資料欄位、token 長度與範例。
- `run-sft`：執行 SFT。
- `run-ppo`：執行 PPO。
- `run-probe`：執行 base/SFT/PPO 推論比較。

若未來新增訓練階段，例如 reward model training，通常會先在這裡新增子命令。

### `config.py`

負責讀 config 與處理專案相對路徑。

重要函式：

- `load_config(path)`：讀取 YAML，並把 `_config_path` 寫入 config。
- `project_path(value)`：如果路徑是相對路徑，就轉成專案根目錄下的絕對路徑。

目前專案根目錄由此推得：

```text
/beegfs/home/screw3939/llm_sft_rl_framework
```

### `data.py`

資料載入與欄位標準化。

重要函式：

- `load_hf_split(config, task)`：用 `datasets.load_dataset()` 載入 Hugging Face dataset split，並取小 subset。
- `message_to_text(messages)`：把 chat-style `messages` 轉成純文字。
- `normalize_sft_example(example, config)`：把 SFT example 轉成 `{"text": "..."}`
- `normalize_ppo_example(example, config)`：把 PPO example 轉成 `{"prompt": "..."}`
- `build_sft_datasets(config)`：建立 SFT train/eval dataset，最後只保留 `text` 欄位。
- `build_ppo_dataset(config)`：建立 PPO prompt dataset，最後只保留 `prompt` 欄位。

目前 SFT 支援三種輸入優先順序：

1. 若原始資料有 `messages` 且是 list，轉成 `text`。
2. 若有 `dataset.text_field` 指定的欄位，直接當 `text`。
3. 否則使用 `prompt_field` + `completion_field` 組成 text。

目前 PPO 支援三種 prompt 欄位優先順序：

1. `prompt_field`
2. `query_field`
3. `text_field`

注意：SFT/PPO normalization 後會移除原始欄位，只留下 `text` 或 `prompt`。這是刻意設計，避免 TRL 自動把資料誤判為 conversational format 並要求 tokenizer 有 chat template。

### `dry_run.py`

資料檢查工具。

它會：

- 載入 tokenizer。
- 載入並標準化 dataset。
- 計算 token 長度統計。
- 印出欄位與 sample。

SFT 會檢查 `text` 欄位；PPO 會檢查 `prompt` 欄位。

建議每次換模型或資料集時，先跑：

```bash
scripts/dry_run_data.sh configs/your_sft.yaml
scripts/dry_run_data.sh configs/your_ppo.yaml
```

### `train_sft.py`

SFT 訓練入口。

目前流程：

1. 建立 run directory。
2. 保存 config 與 environment snapshot。
3. 用 `build_sft_datasets()` 取得 `text` dataset。
4. 載入 tokenizer。
5. 載入 causal LM base model。
6. 若 `lora.enabled: true`，建立 PEFT LoRA config。
7. 用 TRL `SFTTrainer` 訓練。
8. 保存 final adapter/model 到 `run_dir/final`。
9. 寫 `RUN_SUMMARY.md`。

目前訓練使用：

- `dataset_text_field="text"`
- LoRA target modules 由 YAML 控制
- `fp16`/`bf16` 由 YAML 控制

### `train_ppo.py`

PPO 訓練入口。

目前流程：

1. 建立 run directory。
2. 保存 config 與 environment snapshot。
3. 載入 tokenizer。
4. 用 `build_ppo_dataset()` 取得 `prompt` dataset。
5. 將 prompt tokenize 成 `input_ids`/`attention_mask`。
6. 載入 policy model：base model + SFT LoRA adapter，adapter 可訓練。
7. 載入 ref policy：base model + SFT LoRA adapter，adapter 不訓練。
8. 建立 reward model：`AutoModelForSequenceClassification(num_labels=1)`。
9. 建立 value model：`AutoModelForSequenceClassification(num_labels=1)`。
10. 用 TRL `PPOTrainer(...).train()` 執行 PPO。
11. 保存 final adapter/model 到 `run_dir/final`。
12. 寫 `RUN_SUMMARY.md`。

重要限制：

- 目前 reward/value heads 是隨機初始化的 smoke-test heads。
- 這代表目前 PPO 只驗證 pipeline，不代表 reward 品質可靠。
- 若要做真正 RLHF，需要新增 reward model training 或接入明確 rule-based reward。

### `probe.py`

推論比較工具。

目前比較三個變體：

- base model
- base + SFT adapter
- base + PPO adapter

它會：

1. 建立 run directory。
2. 載入 tokenizer。
3. 依序載入 base/SFT/PPO 模型。
4. 對 YAML 中的 prompts 生成文字。
5. 保存：
   - `generations.json`
   - `GENERATIONS.md`
   - `RUN_SUMMARY.md`

用途是確認訓練產物可以被正確載入並生成，不是評估最終品質。

### `rewards.py`

目前保留早期 rule-based reward 雛形：

- `length_reward(text, target_min_chars, target_max_chars)`

它會偏好長度落在指定範圍內的回答。

目前此函式沒有接到新版 `PPOTrainer` 主流程中。若未來要做 rule-based PPO，需要新增 adapter，把文字輸出轉成 reward tensor，或改寫/擴充 PPO 流程。

### `run_utils.py`

共用 run 管理工具。

重要函式：

- `timestamp()`：產生 run 時間戳。
- `create_run_dir(config, kind)`：依照 `run.output_root` 和 `run.name` 建立 run 目錄。
- `write_json(path, data)`：保存 JSON。
- `snapshot_run(run_dir, config, command)`：保存 config 與 environment。
- `git_revision()`：若專案是 git repo，抓 git revision。
- `write_run_summary(run_dir, title, lines)`：寫 `RUN_SUMMARY.md`。

## YAML Config 說明

### 共用 `run`

```yaml
run:
  name: sft_smoke
  output_root: outputs/runs/sft_smoke
  seed: 42
```

- `name`：run 名稱，會出現在輸出資料夾名稱。
- `output_root`：輸出根目錄。相對路徑會視為專案根目錄下路徑。
- `seed`：目前部分 config 有保留，但程式尚未完整統一設定所有 random seed。

輸出目錄格式：

```text
outputs/runs/<kind>/<YYYYMMDD_HHMMSS>_<run.name>/
```

### SFT Config：`configs/sft_smoke.yaml`

#### `model`

```yaml
model:
  name_or_path: HuggingFaceTB/SmolLM2-135M
  trust_remote_code: false
```

- `name_or_path`：Hugging Face model id 或本地模型路徑。
- `trust_remote_code`：是否允許載入模型 repo 自訂 Python code。安全起見預設 `false`。

#### `dataset`

```yaml
dataset:
  name: trl-lib/Capybara
  split: train
  train_examples: 256
  eval_examples: 32
  source_format: messages
  text_field: text
  prompt_field: prompt
  completion_field: completion
```

- `name`：Hugging Face dataset id，或可被 `datasets.load_dataset()` 讀取的本地資料格式/路徑。
- `split`：dataset split，例如 `train`。
- `train_examples`：訓練 subset 數量。
- `eval_examples`：eval subset 數量。
- `source_format`：目前只作為人類辨識用途，程式主要看欄位。
- `text_field`：若資料已有完整訓練文字，使用此欄位。
- `prompt_field`：prompt 欄位名稱。
- `completion_field`：completion/answer 欄位名稱。

SFT 最終會轉成：

```json
{"text": "..."}
```

#### `training`

```yaml
training:
  max_seq_length: 512
  max_steps: 20
  per_device_train_batch_size: 1
  per_device_eval_batch_size: 1
  gradient_accumulation_steps: 8
  learning_rate: 0.0002
  logging_steps: 1
  save_steps: 10
  save_total_limit: 2
  eval_steps: 10
  fp16: true
  bf16: false
  gradient_checkpointing: true
```

- `max_seq_length`：SFT token 截斷長度。
- `max_steps`：訓練步數。smoke test 用小值。
- `per_device_train_batch_size`：每張 GPU 的 micro batch size。
- `per_device_eval_batch_size`：eval batch size。
- `gradient_accumulation_steps`：梯度累積步數。有效 batch 約為 micro batch 乘上此值。
- `learning_rate`：學習率。
- `logging_steps`：每幾步印 log。
- `save_steps`：每幾步保存 checkpoint。
- `save_total_limit`：最多保留幾個 checkpoint。
- `eval_steps`：每幾步 eval。
- `fp16`：V100 建議使用 `true`。
- `bf16`：V100 不適合 bf16，通常設 `false`。
- `gradient_checkpointing`：省顯存，但可能稍慢。

#### `lora`

```yaml
lora:
  enabled: true
  r: 8
  alpha: 16
  dropout: 0.05
  target_modules:
    - q_proj
    - k_proj
    - v_proj
    - o_proj
```

- `enabled`：是否使用 LoRA。
- `r`：LoRA rank。
- `alpha`：LoRA scaling。
- `dropout`：LoRA dropout。
- `target_modules`：要套 LoRA 的 module 名稱。

重要：不同模型的 module 名稱可能不同。Llama/SmolLM 類常見 `q_proj/k_proj/v_proj/o_proj`；GPT-2 類可能是 `c_attn/c_proj`。換模型時最常需要改這裡。

### PPO Config：`configs/ppo_smoke.yaml`

#### `model`

```yaml
model:
  base_model_name_or_path: HuggingFaceTB/SmolLM2-135M
  sft_adapter_path: outputs/runs/sft_smoke/20260428_112148_sft_smoke/final
  trust_remote_code: false
```

- `base_model_name_or_path`：與 SFT 使用的 base model 應一致。
- `sft_adapter_path`：SFT 輸出的 adapter 目錄。PPO policy/ref_policy 會從這裡載入。
- `trust_remote_code`：同 SFT。

#### `dataset`

```yaml
dataset:
  name: trl-internal-testing/descriptiveness-sentiment-trl-style
  split: descriptiveness
  prompt_examples: 64
  prompt_field: prompt
  query_field: query
  text_field: text
```

- `name`：PPO prompt dataset。
- `split`：dataset split。
- `prompt_examples`：PPO 使用的 prompt 數量。
- `prompt_field`：優先使用的 prompt 欄位。
- `query_field`：備用 prompt 欄位。
- `text_field`：再備用 prompt 欄位。

PPO 最終會轉成：

```json
{"prompt": "..."}
```

#### `ppo`

```yaml
ppo:
  response_length: 32
  max_prompt_length: 256
  total_episodes: 64
  per_device_train_batch_size: 1
  gradient_accumulation_steps: 1
  num_mini_batches: 1
  num_ppo_epochs: 1
  learning_rate: 0.000003
  logging_steps: 1
  save_steps: 32
  save_total_limit: 1
  fp16: true
  bf16: false
```

- `response_length`：每個 prompt 最多生成幾個新 token。
- `max_prompt_length`：prompt token 截斷長度。
- `total_episodes`：PPO episode 數。
- `per_device_train_batch_size`：每裝置 batch size。
- `gradient_accumulation_steps`：梯度累積。
- `num_mini_batches`：PPO mini-batch 數。
- `num_ppo_epochs`：每批資料 PPO 更新 epoch 數。
- `learning_rate`：PPO learning rate。
- `logging_steps`：log 間隔。
- `save_steps`：checkpoint 間隔。
- `save_total_limit`：checkpoint 保留數。
- `fp16`/`bf16`：同 SFT，V100 通常 `fp16: true`、`bf16: false`。

#### `reward`

```yaml
reward:
  type: rule_length
  target_min_chars: 40
  target_max_chars: 240
```

目前這段是保留規劃用，現有新版 PPO 流程尚未使用它。現在的 PPO reward/value 是隨機初始化的 sequence-classification heads，只用來驗證 PPO pipeline 能跑。

若要做真正 RL，下一步應該明確決定：

- 訓練 reward model。
- 或實作 rule-based reward adapter。
- 或改用 DPO/ORPO 類不需要 online reward model 的方法。

### Probe Config：`configs/probe_smoke.yaml`

#### `model`

```yaml
model:
  base_model_name_or_path: HuggingFaceTB/SmolLM2-135M
  sft_adapter_path: outputs/runs/sft_smoke/20260428_112148_sft_smoke/final
  ppo_adapter_path: outputs/runs/ppo_smoke/20260428_114319_ppo_smoke/final
  local_files_only: true
```

- `base_model_name_or_path`：base model。
- `sft_adapter_path`：SFT adapter。
- `ppo_adapter_path`：PPO adapter。
- `local_files_only`：是否只讀本地 cache/本地檔案。若模型尚未下載，需設 `false` 或先下載。

#### `generation`

```yaml
generation:
  max_new_tokens: 48
  do_sample: false
  temperature: 1.0
  top_p: 1.0
```

- `max_new_tokens`：生成長度。
- `do_sample`：是否抽樣。比較模型時建議先用 `false` 取得 deterministic 結果。
- `temperature`：抽樣溫度。
- `top_p`：nucleus sampling 參數。

#### `probe`

```yaml
probe:
  prompts:
    - "..."
```

- `prompts`：要比較的 prompt 清單。

## 自訂資料集如何預處理

### SFT 資料格式

框架內部最終需要：

```jsonl
{"text": "user: ...\nassistant: ..."}
```

或使用 prompt/completion 原始欄位：

```jsonl
{"prompt": "Explain SFT in one paragraph.", "completion": "SFT means ..."}
```

或 chat messages：

```jsonl
{
  "messages": [
    {"role": "user", "content": "Explain SFT in one paragraph."},
    {"role": "assistant", "content": "SFT means ..."}
  ]
}
```

目前 `data.py` 會把 `messages` 轉成：

```text
user: Explain SFT in one paragraph.
assistant: SFT means ...
```

如果你要用本地 JSONL，建議先轉成最簡單的 `text` 欄位：

```jsonl
{"text": "user: Explain SFT in one paragraph.\nassistant: SFT means supervised fine-tuning..."}
{"text": "user: Give one benefit of LoRA.\nassistant: LoRA reduces trainable parameters..."}
```

然後建立新 config，例如：

```yaml
dataset:
  name: json
  split: train
  data_files: data/my_sft_train.jsonl
  train_examples: 1000
  eval_examples: 100
  text_field: text
  prompt_field: prompt
  completion_field: completion
```

不過目前 `load_hf_split()` 還沒有支援 `data_files` 參數。若要直接讀本地 JSONL，需要修改 `data.py`：

```python
dataset = load_dataset(
    dataset_cfg["name"],
    data_files=dataset_cfg.get("data_files"),
    split=dataset_cfg.get("split", "train"),
)
```

因此目前有兩條路：

1. 把資料上傳/整理成 Hugging Face dataset id，直接改 `dataset.name`。
2. 或小改 `data.py` 支援 `data_files`，再用本地 JSONL。

### PPO 資料格式

PPO 目前只需要 prompts。框架內部最終需要：

```jsonl
{"prompt": "Write a helpful explanation of LoRA."}
{"prompt": "Continue this story: The researcher checked the loss curve and"}
```

若你的資料是 preference 格式：

```jsonl
{"prompt": "...", "chosen": "...", "rejected": "..."}
```

目前 PPO 只會使用 `prompt`，不會使用 `chosen/rejected`。這些欄位未來可拿來訓練 reward model 或 DPO。

### Reward model 資料格式

目前尚未實作 reward model training，但建議保留 preference 格式：

```jsonl
{"prompt": "...", "chosen": "...", "rejected": "..."}
```

或 conversational preference：

```jsonl
{
  "prompt": "...",
  "chosen": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ],
  "rejected": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ]
}
```

這會讓未來接 reward model 或 DPO 更順。

## 使用自訂模型

### 你需要改哪些 config

SFT：

```yaml
model:
  name_or_path: your-org/your-model
  trust_remote_code: false
```

PPO：

```yaml
model:
  base_model_name_or_path: your-org/your-model
  sft_adapter_path: outputs/runs/sft_smoke/<your_sft_run>/final
  trust_remote_code: false
```

Probe：

```yaml
model:
  base_model_name_or_path: your-org/your-model
  sft_adapter_path: outputs/runs/sft_smoke/<your_sft_run>/final
  ppo_adapter_path: outputs/runs/ppo_smoke/<your_ppo_run>/final
  local_files_only: true
```

### 你最可能需要改的 LoRA target modules

不同模型 module 名稱不同。

目前 SmolLM2/Llama 類：

```yaml
target_modules:
  - q_proj
  - k_proj
  - v_proj
  - o_proj
```

GPT-2 類可能需要：

```yaml
target_modules:
  - c_attn
  - c_proj
```

如果 target module 不對，通常會看到 PEFT 找不到 module 的錯誤。

可用這類指令檢查模型 module 名稱：

```bash
python - <<'PY'
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("your-org/your-model")
for name, _ in model.named_modules():
    if any(key in name for key in ["q_proj", "k_proj", "v_proj", "o_proj", "c_attn", "c_proj"]):
        print(name)
PY
```

### 精度設定

本機 DGX 是 V100。建議：

```yaml
fp16: true
bf16: false
```

不要在 V100 上優先用 bf16。

## 建議的自訂資料接入流程

### 1. 先準備 SFT JSONL

建議格式：

```jsonl
{"text": "user: ...\nassistant: ..."}
```

或：

```jsonl
{"prompt": "...", "completion": "..."}
```

### 2. 準備 PPO prompt JSONL

建議格式：

```jsonl
{"prompt": "..."}
```

如果你已有 preference data，可以保留：

```jsonl
{"prompt": "...", "chosen": "...", "rejected": "..."}
```

但目前 PPO 只會吃 `prompt`。

### 3. 建立新 config

不要直接覆蓋 smoke config，建議複製：

```bash
cp configs/sft_smoke.yaml configs/sft_custom.yaml
cp configs/ppo_smoke.yaml configs/ppo_custom.yaml
cp configs/probe_smoke.yaml configs/probe_custom.yaml
```

然後改：

- model name/path
- dataset name/path
- train/eval examples
- LoRA target modules
- max sequence length
- output root/name

### 4. 先 dry-run

```bash
scripts/dry_run_data.sh configs/sft_custom.yaml
scripts/dry_run_data.sh configs/ppo_custom.yaml
```

要確認：

- 欄位有被正確轉成 `text` 或 `prompt`
- token 長度沒有遠超過 `max_seq_length`
- sample 文字格式正常

### 5. 跑 SFT

```bash
sbatch slurm/sft_smoke.sbatch
```

若使用自訂 config，需改 Slurm script 或直接用：

```bash
scripts/run_sft_smoke.sh configs/sft_custom.yaml
```

在 compute node 上跑。

### 6. 更新 PPO config 的 adapter path

SFT 成功後，把：

```yaml
sft_adapter_path: outputs/runs/sft_smoke/<new_run>/final
```

填入 PPO config。

### 7. 跑 PPO

```bash
scripts/run_ppo_smoke.sh configs/ppo_custom.yaml
```

或用 Slurm script。

### 8. 更新 probe config 並比較

```yaml
sft_adapter_path: outputs/runs/sft_smoke/<new_sft_run>/final
ppo_adapter_path: outputs/runs/ppo_smoke/<new_ppo_run>/final
```

執行：

```bash
scripts/run_probe_smoke.sh configs/probe_custom.yaml
```

## 目前若要完整支援本地 JSONL，建議下一個小改動

目前 `data.py` 最適合 Hugging Face dataset id。若你要直接放自訂資料在專案目錄，例如：

```text
data/custom/sft_train.jsonl
data/custom/ppo_prompts.jsonl
```

建議下一步修改 `load_hf_split()`，支援：

```yaml
dataset:
  name: json
  data_files: data/custom/sft_train.jsonl
  split: train
```

這個修改很小，但會讓自訂資料接入順很多。

## 常見問題

### 1. 為什麼 SFT normalization 後只保留 `text`？

因為 TRL 會根據欄位自動判斷資料格式。如果保留 `messages`，TRL 可能把資料當 conversational dataset，然後要求 tokenizer 有 `chat_template`。SmolLM2-135M tokenizer 沒有合適 chat template，所以我們先轉成純 `text`，避免誤判。

### 2. 為什麼 PPO 的 reward 目前不可信？

目前 reward/value model 是從 base model 建立的 sequence-classification head，`score.weight` 是隨機初始化。這足以測 PPO 程式能跑，但沒有真實人類偏好或規則意義。

### 3. SFT 和 PPO adapter 生成結果很像，是否代表 PPO 沒用？

不一定。目前 PPO 只跑 64 episodes，而且 reward 是 smoke-test head。這個階段目標是工程閉環，不是品質提升。若要看到有意義差異，需要可靠 reward、更多資料、更多訓練與 eval。

### 4. 如果模型 OOM 怎麼辦？

優先調小：

- `per_device_train_batch_size`
- `gradient_accumulation_steps`
- `max_seq_length`
- `response_length`
- `total_episodes`

對 V100，維持：

```yaml
fp16: true
bf16: false
```

### 5. 什麼檔案最常需要改？

使用自訂模型/資料時最常改：

- `configs/sft_custom.yaml`
- `configs/ppo_custom.yaml`
- `configs/probe_custom.yaml`
- `src/llm_sft_rl/data.py`，如果資料格式很特殊或要支援本地 JSONL

通常不需要改：

- `cli.py`
- `run_utils.py`
- shell scripts，除非要換固定 config 名稱或 Slurm 行為
