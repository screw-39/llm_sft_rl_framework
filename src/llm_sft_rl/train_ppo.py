from __future__ import annotations

from typing import Any

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer
from trl import PPOConfig, PPOTrainer

from .data import build_ppo_dataset
from .config import project_path
from .run_utils import create_run_dir, snapshot_run, write_run_summary


def _load_policy(model_cfg: dict[str, Any], *, trainable_adapter: bool) -> Any:
    model_name = model_cfg["base_model_name_or_path"]
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
    )
    adapter_path = model_cfg.get("sft_adapter_path")
    if adapter_path:
        model = PeftModel.from_pretrained(
            model,
            project_path(adapter_path),
            is_trainable=trainable_adapter,
        )
    return model


def _load_score_model(model_cfg: dict[str, Any], tokenizer: AutoTokenizer) -> Any:
    model = AutoModelForSequenceClassification.from_pretrained(
        model_cfg["base_model_name_or_path"],
        num_labels=1,
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    return model


def run_ppo(config: dict[str, Any], command: list[str]) -> None:
    run_dir = create_run_dir(config, "ppo")
    snapshot_run(run_dir, config, command)

    model_cfg = config["model"]
    ppo_cfg = config["ppo"]
    model_name = model_cfg["base_model_name_or_path"]

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    prompt_dataset = build_ppo_dataset(config)
    tokenized_dataset = prompt_dataset.map(
        lambda row: tokenizer(
            row["prompt"],
            truncation=True,
            max_length=int(ppo_cfg["max_prompt_length"]),
        ),
        remove_columns=prompt_dataset.column_names,
    )
    tokenized_dataset = tokenized_dataset.select(
        range(min(int(ppo_cfg["total_episodes"]), len(tokenized_dataset)))
    )

    policy = _load_policy(model_cfg, trainable_adapter=True)
    ref_policy = _load_policy(model_cfg, trainable_adapter=False)
    reward_model = _load_score_model(model_cfg, tokenizer)
    value_model = _load_score_model(model_cfg, tokenizer)

    for loaded_model in (policy, ref_policy, reward_model, value_model):
        loaded_model.config.pad_token_id = tokenizer.pad_token_id

    ppo_args = PPOConfig(
        output_dir=str(run_dir / "checkpoints"),
        per_device_train_batch_size=int(ppo_cfg["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(ppo_cfg["gradient_accumulation_steps"]),
        num_mini_batches=int(ppo_cfg["num_mini_batches"]),
        total_episodes=int(ppo_cfg["total_episodes"]),
        learning_rate=float(ppo_cfg["learning_rate"]),
        num_ppo_epochs=int(ppo_cfg["num_ppo_epochs"]),
        response_length=int(ppo_cfg["response_length"]),
        logging_steps=int(ppo_cfg["logging_steps"]),
        save_steps=int(ppo_cfg["save_steps"]),
        save_total_limit=int(ppo_cfg["save_total_limit"]),
        fp16=bool(ppo_cfg.get("fp16", False)),
        bf16=bool(ppo_cfg.get("bf16", False)),
        report_to=[],
    )

    trainer = PPOTrainer(
        config=ppo_args,
        processing_class=tokenizer,
        policy=policy,
        ref_policy=ref_policy,
        reward_model=reward_model,
        value_model=value_model,
        train_dataset=tokenized_dataset,
        eval_dataset=tokenized_dataset,
    )
    trainer.train()

    trainer.save_model(str(run_dir / "final"))
    tokenizer.save_pretrained(str(run_dir / "final"))
    write_run_summary(
        run_dir,
        "PPO Smoke Test",
        [
            f"Model: `{model_name}`",
            f"SFT adapter: `{model_cfg.get('sft_adapter_path')}`",
            f"Dataset: `{config['dataset']['name']}`",
            f"Prompt examples: `{len(tokenized_dataset)}`",
            "Reward/value heads are randomly initialized smoke-test sequence-classification heads.",
            "Final model saved under `final/`.",
        ],
    )
