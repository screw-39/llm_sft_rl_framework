from __future__ import annotations

import gc
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import project_path
from .run_utils import create_run_dir, snapshot_run, write_json, write_run_summary


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_model(model_name: str, adapter_path: str | None, local_files_only: bool) -> Any:
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        local_files_only=local_files_only,
    )
    if adapter_path:
        model = PeftModel.from_pretrained(
            model,
            project_path(adapter_path),
            is_trainable=False,
            local_files_only=local_files_only,
        )
    model.eval()
    model.to(_device())
    return model


def _generate(model: Any, tokenizer: AutoTokenizer, prompt: str, generation_cfg: dict[str, Any]) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(_device())
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=int(generation_cfg["max_new_tokens"]),
            do_sample=bool(generation_cfg["do_sample"]),
            temperature=float(generation_cfg["temperature"]),
            top_p=float(generation_cfg["top_p"]),
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    generated = output[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated, skip_special_tokens=True)


def run_probe(config: dict[str, Any], command: list[str]) -> None:
    run_dir = create_run_dir(config, "probe")
    snapshot_run(run_dir, config, command)

    model_cfg = config["model"]
    probe_cfg = config["probe"]
    generation_cfg = config["generation"]
    model_name = model_cfg["base_model_name_or_path"]
    local_files_only = bool(model_cfg.get("local_files_only", False))

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        local_files_only=local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    variants = [
        ("base", None),
        ("sft", model_cfg["sft_adapter_path"]),
        ("ppo", model_cfg["ppo_adapter_path"]),
    ]

    results: list[dict[str, Any]] = []
    for variant_name, adapter_path in variants:
        model = _load_model(model_name, adapter_path, local_files_only)
        for prompt in probe_cfg["prompts"]:
            text = _generate(model, tokenizer, prompt, generation_cfg)
            results.append(
                {
                    "variant": variant_name,
                    "adapter_path": adapter_path,
                    "prompt": prompt,
                    "completion": text,
                }
            )
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    write_json(run_dir / "generations.json", results)
    _write_generations_markdown(run_dir, results)
    write_run_summary(
        run_dir,
        "Inference Probe",
        [
            f"Model: `{model_name}`",
            f"SFT adapter: `{model_cfg['sft_adapter_path']}`",
            f"PPO adapter: `{model_cfg['ppo_adapter_path']}`",
            f"Prompts: `{len(probe_cfg['prompts'])}`",
            f"Device: `{_device()}`",
            "Generated comparisons saved in `generations.json` and `GENERATIONS.md`.",
        ],
    )


def _write_generations_markdown(run_dir, results: list[dict[str, Any]]) -> None:
    lines = ["# Probe Generations", ""]
    for item in results:
        lines.extend(
            [
                f"## {item['variant']}",
                "",
                "Prompt:",
                "",
                "```text",
                item["prompt"],
                "```",
                "",
                "Completion:",
                "",
                "```text",
                item["completion"],
                "```",
                "",
            ]
        )
    (run_dir / "GENERATIONS.md").write_text("\n".join(lines), encoding="utf-8")
