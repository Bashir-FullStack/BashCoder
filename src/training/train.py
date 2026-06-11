#!/usr/bin/env python3
"""
Distributed training script for BashCoder.
Supports DeepSpeed ZeRO-3, LoRA, Flash Attention.
"""
import argparse
import os
import yaml
from pathlib import Path
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from datasets import load_from_disk
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import deepspeed

def load_config(config_path: str):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train_1b.yaml")
    parser.add_argument("--local_rank", type=int, default=-1)
    parser.add_argument("--deepspeed", default=None)
    args = parser.parse_args()
    
    config = load_config(args.config)
    model_cfg = config["model"]
    data_cfg = config["data"]
    train_cfg = config["training"]
    peft_cfg = config.get("peft", {})
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["tokenizer"],
        trust_remote_code=True,
        use_fast=True,
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    
    # Load model
    print(f"Loading model: {model_cfg['name']}")
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["name"],
        torch_dtype=getattr(torch, model_cfg["torch_dtype"]),
        trust_remote_code=True,
        use_flash_attention_2=model_cfg.get("use_flash_attention", False),
    )
    
    if model_cfg.get("gradient_checkpointing", False):
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    
    # LoRA
    if peft_cfg.get("use_lora", False):
        print("Applying LoRA...")
        model = prepare_model_for_kbit_training(model)
        lora_config = LoraConfig(
            r=peft_cfg["lora_r"],
            lora_alpha=peft_cfg["lora_alpha"],
            lora_dropout=peft_cfg["lora_dropout"],
            target_modules=peft_cfg["target_modules"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
    
    # Load data
    print("Loading tokenized data...")
    train_dataset = load_from_disk(data_cfg["train_path"])
    val_dataset = load_from_disk(data_cfg["val_path"])
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=train_cfg["output_dir"],
        num_train_epochs=train_cfg["num_train_epochs"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=train_cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
        warmup_ratio=train_cfg["warmup_ratio"],
        lr_scheduler_type=train_cfg["lr_scheduler_type"],
        logging_steps=train_cfg["logging_steps"],
        eval_steps=train_cfg["eval_steps"],
        save_steps=train_cfg["save_steps"],
        save_total_limit=train_cfg["save_total_limit"],
        bf16=train_cfg["bf16"],
        tf32=train_cfg["tf32"],
        dataloader_pin_memory=train_cfg["dataloader_pin_memory"],
        ddp_find_unused_parameters=train_cfg["ddp_find_unused_parameters"],
        report_to=train_cfg["report_to"],
        run_name=train_cfg["run_name"],
        deepspeed=args.deepspeed or config.get("deepspeed", {}).get("config"),
        remove_unused_columns=False,
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )
    
    print("Starting training...")
    trainer.train()
    
    # Save final model
    final_dir = Path(train_cfg["output_dir"]).parent / "final" / Path(train_cfg["output_dir"]).name
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"Model saved to {final_dir}")

if __name__ == "__main__":
    main()