from __future__ import annotations

from typing import Any

from datasets import Dataset, load_dataset


def load_hf_split(config: dict[str, Any], task: str) -> Dataset:
    dataset_cfg = config["dataset"]
    dataset = load_dataset(dataset_cfg["name"], split=dataset_cfg.get("split", "train"))
    limit_key = {
        "sft_train": "train_examples",
        "sft_eval": "eval_examples",
        "ppo": "prompt_examples",
    }[task]
    limit = int(dataset_cfg.get(limit_key, 0))
    if task == "sft_eval":
        train_examples = int(dataset_cfg.get("train_examples", 0))
        start = train_examples
        stop = train_examples + limit
        return dataset.select(range(start, min(stop, len(dataset))))
    if limit > 0:
        return dataset.select(range(min(limit, len(dataset))))
    return dataset


def message_to_text(messages: list[dict[str, str]]) -> str:
    parts = []
    for message in messages:
        role = message.get("role", "unknown")
        content = message.get("content", "")
        parts.append(f"{role}: {content}")
    return "\n".join(parts)


def normalize_sft_example(example: dict[str, Any], config: dict[str, Any]) -> dict[str, str]:
    dataset_cfg = config["dataset"]
    if "messages" in example and isinstance(example["messages"], list):
        return {"text": message_to_text(example["messages"])}

    text_field = dataset_cfg.get("text_field", "text")
    if text_field in example and example[text_field]:
        return {"text": str(example[text_field])}

    prompt_field = dataset_cfg.get("prompt_field", "prompt")
    completion_field = dataset_cfg.get("completion_field", "completion")
    prompt = str(example.get(prompt_field, ""))
    completion = str(example.get(completion_field, ""))
    return {"text": f"prompt: {prompt}\ncompletion: {completion}"}


def normalize_ppo_example(example: dict[str, Any], config: dict[str, Any]) -> dict[str, str]:
    dataset_cfg = config["dataset"]
    for field in (
        dataset_cfg.get("prompt_field", "prompt"),
        dataset_cfg.get("query_field", "query"),
        dataset_cfg.get("text_field", "text"),
    ):
        if field in example and example[field]:
            return {"prompt": str(example[field])}
    raise ValueError(f"Could not find a prompt-like field in example keys: {sorted(example)}")


def build_sft_datasets(config: dict[str, Any]) -> tuple[Dataset, Dataset]:
    train_source = load_hf_split(config, "sft_train")
    eval_source = load_hf_split(config, "sft_eval")
    train = train_source.map(
        lambda row: normalize_sft_example(row, config),
        remove_columns=train_source.column_names,
    )
    eval_dataset = eval_source.map(
        lambda row: normalize_sft_example(row, config),
        remove_columns=eval_source.column_names,
    )
    return train, eval_dataset


def build_ppo_dataset(config: dict[str, Any]) -> Dataset:
    source = load_hf_split(config, "ppo")
    return source.map(
        lambda row: normalize_ppo_example(row, config),
        remove_columns=source.column_names,
    )
