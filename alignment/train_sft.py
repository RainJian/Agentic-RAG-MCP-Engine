"""Train standalone QLoRA SFT control adapter on Qwen2.5-7B-Instruct Chosen responses."""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import load_settings


def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA SFT control-group training on RTX 5060 Ti.")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-length", type=int, default=1024)
    args = parser.parse_args()

    settings = load_settings()
    llm_cfg = settings["llm"]
    root = Path(settings["project"]["root_dir"])
    base_model_path = llm_cfg["safetensors_model_path"]
    out_dir = Path(llm_cfg["sft_lora_adapter_path"])
    out_dir.mkdir(parents=True, exist_ok=True)

    train_file = root / "data" / "dpo_dataset" / "dpo_train.jsonl"
    eval_file = root / "data" / "dpo_dataset" / "dpo_eval.jsonl"
    if not train_file.exists():
        raise FileNotFoundError(f"Missing {train_file}. Run alignment/gen_dpo_pairs.py first.")

    ds = load_dataset(
        "json",
        data_files={"train": str(train_file), "eval": str(eval_file)},
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Prompt-completion pairs enable completion_only_loss cleanly without modifying chat template
    def format_sample(row: dict) -> dict:
        prompt_str = tokenizer.apply_chat_template(
            row["prompt"], tokenize=False, add_generation_prompt=True
        )
        completion_str = row["chosen"][0]["content"] + tokenizer.eos_token
        return {"prompt": prompt_str, "completion": completion_str}

    train_ds = ds["train"].map(format_sample, remove_columns=ds["train"].column_names)
    eval_ds = ds["eval"].map(format_sample, remove_columns=ds["eval"].column_names)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    print(f"Loading NF4 base model from {base_model_path}...")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        quantization_config=bnb_config,
        device_map="auto",
        dtype=torch.bfloat16,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    sft_cfg_params = inspect.signature(SFTConfig.__init__).parameters
    cfg_kwargs = {
        "output_dir": str(out_dir / "runs"),
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "num_train_epochs": args.epochs,
        "max_steps": args.max_steps,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 5,
        "bf16": True,
        "gradient_checkpointing": True,
        "optim": "paged_adamw_8bit",
        "logging_steps": 5,
        "eval_strategy": "steps",
        "eval_steps": 25,
        "save_strategy": "no",
        "report_to": "none",
        "max_length": args.max_length,
        "completion_only_loss": True,
        "packing": False,
        "remove_unused_columns": False,
    }
    training_args = SFTConfig(**{k: v for k, v in cfg_kwargs.items() if k in sft_cfg_params})

    trainer_params = inspect.signature(SFTTrainer.__init__).parameters
    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_ds,
        "eval_dataset": eval_ds,
        "peft_config": peft_config,
    }
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)
    torch.cuda.reset_peak_memory_stats()
    train_res = trainer.train()
    eval_res = trainer.evaluate()
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)

    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    metrics = {
        "train_loss": round(float(train_res.training_loss), 4),
        "eval_metrics": {
            k: round(float(v), 4) for k, v in eval_res.items() if isinstance(v, (int, float))
        },
        "peak_vram_gb": round(peak_vram_gb, 2),
        "train_samples": len(train_ds),
        "eval_samples": len(eval_ds),
        "adapter_dir": str(out_dir),
    }
    reports_dir = root / "eval" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "sft_training_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
