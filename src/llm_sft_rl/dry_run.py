from __future__ import annotations

from statistics import mean
from typing import Any

from transformers import AutoTokenizer

from .data import build_ppo_dataset, build_sft_datasets


def _summarize_lengths(values: list[int]) -> dict[str, float | int]:
    if not values:
        return {"count": 0}
    ordered = sorted(values)
    return {
        "count": len(values),
        "min": ordered[0],
        "mean": round(mean(ordered), 2),
        "p50": ordered[len(ordered) // 2],
        "max": ordered[-1],
    }


def dry_run_data(config: dict[str, Any]) -> None:
    model_cfg = config["model"]
    model_name = model_cfg.get("name_or_path") or model_cfg.get("base_model_name_or_path")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if "training" in config:
        train, eval_dataset = build_sft_datasets(config)
        train_lengths = [len(tokenizer(row["text"]).input_ids) for row in train]
        eval_lengths = [len(tokenizer(row["text"]).input_ids) for row in eval_dataset]
        print("task: sft")
        print(f"model: {model_name}")
        print(f"dataset: {config['dataset']['name']}")
        print(f"train columns: {train.column_names}")
        print(f"train token lengths: {_summarize_lengths(train_lengths)}")
        print(f"eval token lengths: {_summarize_lengths(eval_lengths)}")
        print("sample text:")
        print(train[0]["text"][:800])
        return

    ppo_dataset = build_ppo_dataset(config)
    prompt_lengths = [len(tokenizer(row["prompt"]).input_ids) for row in ppo_dataset]
    print("task: ppo")
    print(f"model: {model_name}")
    print(f"dataset: {config['dataset']['name']}")
    print(f"columns: {ppo_dataset.column_names}")
    print(f"prompt token lengths: {_summarize_lengths(prompt_lengths)}")
    print("sample prompt:")
    print(ppo_dataset[0]["prompt"][:800])
