from __future__ import annotations

from typing import Any

from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from .data import build_sft_datasets
from .run_utils import create_run_dir, snapshot_run, write_run_summary


def run_sft(config: dict[str, Any], command: list[str]) -> None:
    run_dir = create_run_dir(config, "sft")
    snapshot_run(run_dir, config, command)

    model_cfg = config["model"]
    training_cfg = config["training"]
    lora_cfg = config["lora"]

    train_dataset, eval_dataset = build_sft_datasets(config)
    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["name_or_path"],
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["name_or_path"],
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
    )

    peft_config = None
    if bool(lora_cfg.get("enabled", True)):
        peft_config = LoraConfig(
            r=int(lora_cfg["r"]),
            lora_alpha=int(lora_cfg["alpha"]),
            lora_dropout=float(lora_cfg["dropout"]),
            target_modules=list(lora_cfg["target_modules"]),
            task_type="CAUSAL_LM",
        )

    sft_args = SFTConfig(
        output_dir=str(run_dir / "checkpoints"),
        max_seq_length=int(training_cfg["max_seq_length"]),
        max_steps=int(training_cfg["max_steps"]),
        per_device_train_batch_size=int(training_cfg["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(training_cfg["per_device_eval_batch_size"]),
        gradient_accumulation_steps=int(training_cfg["gradient_accumulation_steps"]),
        learning_rate=float(training_cfg["learning_rate"]),
        logging_steps=int(training_cfg["logging_steps"]),
        save_steps=int(training_cfg["save_steps"]),
        save_total_limit=int(training_cfg["save_total_limit"]),
        eval_steps=int(training_cfg["eval_steps"]),
        fp16=bool(training_cfg.get("fp16", False)),
        bf16=bool(training_cfg.get("bf16", False)),
        gradient_checkpointing=bool(training_cfg.get("gradient_checkpointing", False)),
        evaluation_strategy="steps",
        report_to=[],
        dataset_text_field="text",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(str(run_dir / "final"))

    write_run_summary(
        run_dir,
        "SFT Smoke Test",
        [
            f"Model: `{model_cfg['name_or_path']}`",
            f"Dataset: `{config['dataset']['name']}`",
            f"Train examples: `{len(train_dataset)}`",
            f"Eval examples: `{len(eval_dataset)}`",
            "Final model/adapters saved under `final/`.",
        ],
    )
