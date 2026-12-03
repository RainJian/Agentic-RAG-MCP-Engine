"""Train QLoRA DPO adapter on Qwen2.5-7B-Instruct within 16GB VRAM using TRL DPOTrainer."""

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
from trl import DPOConfig, DPOTrainer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import load_settings


def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA DPO fine-tuning on RTX 5060 Ti 16GB.")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1, help="Optional step cap for smoke runs.")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--max-length", type=int, default=1024)
    args = parser.parse_args()

    settings = load_settings()
    llm_cfg = settings["llm"]
    root = Path(settings["project"]["root_dir"])
    base_model_path = llm_cfg["safetensors_model_path"]
    out_dir = Path(llm_cfg["lora_adapter_path"])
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
    tokenizer.padding_side = "left"

    # Format conversational prompt/chosen/rejected into strings for maximum TRL compatibility
    def format_sample(row: dict) -> dict:
        prompt_str = tokenizer.apply_chat_template(
            row["prompt"], tokenize=False, add_generation_prompt=True
        )
        chosen_str = row["chosen"][0]["content"] + tokenizer.eos_token
        rejected_str = row["rejected"][0]["content"] + tokenizer.eos_token
        return {
            "prompt": prompt_str,
            "chosen": chosen_str,
            "rejected": rejected_str,
        }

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

    dpo_cfg_params = inspect.signature(DPOConfig.__init__).parameters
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
        "beta": args.beta,
        "max_length": args.max_length,
        "remove_unused_columns": False,
    }
    if "max_prompt_length" in dpo_cfg_params:
        cfg_kwargs["max_prompt_length"] = min(768, args.max_length - 192)

    training_args = DPOConfig(**{k: v for k, v in cfg_kwargs.items() if k in dpo_cfg_params})

    trainer_params = inspect.signature(DPOTrainer.__init__).parameters
    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_ds,
        "eval_dataset": eval_ds,
        "peft_config": peft_config,
    }
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = DPOTrainer(**trainer_kwargs)
    torch.cuda.reset_peak_memory_stats()
    train_res = trainer.train()
    eval_res = trainer.evaluate()
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)

    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    metrics = {
        "train_loss": round(float(train_res.training_loss), 4),
        "eval_metrics": {k: round(float(v), 4) for k, v in eval_res.items() if isinstance(v, (int, float))},
        "peak_vram_gb": round(peak_vram_gb, 2),
        "train_samples": len(train_ds),
        "eval_samples": len(eval_ds),
        "adapter_dir": str(out_dir),
    }
    reports_dir = root / "eval" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "dpo_training_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
