"""
Mode-Seeking Preference Alignment (MSPA) Training Script for GraphMPA.

Implements Section 3.2 & Section 4.1 of the ACL 2025 Findings paper:
  - Library: HuggingFace `trl` (`DPOTrainer` + `DPOConfig`) + `peft` (LoRA / QLoRA)
  - Objective: Mode-Seeking (reverse-KL / EXO pairwise loss, `loss_type="exo_pair"`),
    or standard DPO (`loss_type="sigmoid"`) for Table 3 ablation comparison.
  - Paper default hyperparameters: lr=1e-5, effective batch_size=4, epochs=2.

Example (Colab T4 15GB with 4-bit QLoRA):
    python scripts/train_mspa.py \
        --model_name Qwen/Qwen2.5-7B-Instruct \
        --train_file output/pref_train.jsonl \
        --output_dir output/mspa-qwen7b-lora \
        --loss_type ms \
        --load_in_4bit
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path


def load_preference_dataset(train_file: str, use_chat_format: bool = False):
    from datasets import Dataset

    rows = []
    with open(train_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if use_chat_format:
                rows.append(
                    {
                        "prompt": [{"role": "user", "content": item["prompt"]}],
                        "chosen": [{"role": "assistant", "content": item["chosen"]}],
                        "rejected": [{"role": "assistant", "content": item["rejected"]}],
                    }
                )
            else:
                rows.append(
                    {
                        "prompt": item["prompt"],
                        "chosen": item["chosen"],
                        "rejected": item["rejected"],
                    }
                )
    if not rows:
        raise ValueError(f"No training records found in {train_file}")
    return Dataset.from_list(rows)


def parse_args():
    parser = argparse.ArgumentParser(description="Train GraphMPA with Mode-Seeking Preference Alignment")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--train_file", type=str, required=True, help="JSONL with prompt/chosen/rejected.")
    parser.add_argument("--output_dir", type=str, default="output/graphmpa_mspa_lora")
    parser.add_argument(
        "--loss_type",
        type=str,
        choices=["ms", "dpo"],
        default="ms",
        help="'ms' = Mode-Seeking reverse-KL (EXO, paper default); 'dpo' = standard DPO baseline.",
    )
    parser.add_argument("--beta", type=float, default=0.1, help="KL regularization beta.")
    parser.add_argument(
        "--label_smoothing",
        type=float,
        default=1e-3,
        help="Smoothing epsilon in (0, 0.5) for MS/EXO reverse-KL loss.",
    )
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--per_device_batch_size", type=int, default=1)
    parser.add_argument("--grad_accum_steps", type=int, default=4)
    parser.add_argument("--max_length", type=int, default=1536)
    parser.add_argument("--max_prompt_length", type=int, default=1024)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--load_in_4bit", action="store_true", help="Enable 4-bit QLoRA (recommended for Colab T4).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=100)
    return parser.parse_args()


def main():
    args = parse_args()

    import torch
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import DPOConfig, DPOTrainer

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_chat_format = bool(getattr(tokenizer, "chat_template", None))
    dataset = load_preference_dataset(args.train_file, use_chat_format=use_chat_format)
    print(
        f"Loaded {len(dataset)} preference samples from {args.train_file} "
        f"(chat_format={use_chat_format})"
    )

    # Tesla T4 (compute capability 7.5) does not support native bf16 GEMM kernels
    # used by TRL's chunked_logprob; only enable bf16 on Ampere+ (cc >= 8.0).
    has_native_bf16 = (
        torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    )
    compute_dtype = (
        torch.bfloat16
        if has_native_bf16
        else (torch.float16 if torch.cuda.is_available() else torch.float32)
    )

    import transformers

    dtype_kw = (
        "dtype"
        if int(transformers.__version__.split(".")[0]) >= 5
        else "torch_dtype"
    )
    model_kwargs = {
        "device_map": "auto",
        # Explicitly cast non-quantized layers (e.g., lm_head) to fp16 on T4
        # instead of keeping model config's default bfloat16.
        dtype_kw: compute_dtype,
    }
    if args.load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(args.model_name, **model_kwargs)
    model.config.use_cache = False

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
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

    # TRL's `exo_pair` implements the exact reverse-KL Mode-Seeking loss from Ji et al. (2024)
    # used in GraphMPA (Eq. 8 & Eq. 14).
    trl_loss_type = "exo_pair" if args.loss_type == "ms" else "sigmoid"
    label_smoothing = args.label_smoothing if args.loss_type == "ms" else 0.0

    # Build DPOConfig kwargs compatible across TRL versions (0.11 - 1.20+)
    dpo_sig = inspect.signature(DPOConfig.__init__).parameters
    config_kwargs = {
        "output_dir": args.output_dir,
        "loss_type": trl_loss_type,
        "beta": args.beta,
        "label_smoothing": label_smoothing,
        "learning_rate": args.learning_rate,
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.per_device_batch_size,
        "gradient_accumulation_steps": args.grad_accum_steps,
        "bf16": has_native_bf16,
        "fp16": torch.cuda.is_available() and not has_native_bf16,
        "logging_steps": args.logging_steps,
        "save_steps": args.save_steps,
        "save_total_limit": 2,
        "seed": args.seed,
        "report_to": "none",
    }
    if "activation_checkpointing" in dpo_sig:
        config_kwargs["activation_checkpointing"] = True
    elif "gradient_checkpointing" in dpo_sig:
        config_kwargs["gradient_checkpointing"] = True
    if "max_length" in dpo_sig:
        config_kwargs["max_length"] = args.max_length
    if "max_prompt_length" in dpo_sig:
        config_kwargs["max_prompt_length"] = args.max_prompt_length
    if "optim" in dpo_sig and args.load_in_4bit:
        config_kwargs["optim"] = "paged_adamw_8bit"

    training_args = DPOConfig(**config_kwargs)

    trainer_sig = inspect.signature(DPOTrainer.__init__).parameters
    trainer_kwargs = {
        "model": model,
        "ref_model": None,  # PEFT adapter shares frozen base weights as implicit reference policy
        "args": training_args,
        "train_dataset": dataset,
        "peft_config": peft_config,
    }
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = DPOTrainer(**trainer_kwargs)
    trainer.train()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved {args.loss_type.upper()} LoRA adapter to {args.output_dir}")


if __name__ == "__main__":
    main()
