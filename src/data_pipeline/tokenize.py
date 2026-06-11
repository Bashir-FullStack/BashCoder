#!/usr/bin/env python3
"""
Tokenize deduplicated code for LLM training.
Supports multiple tokenizers (DeepSeek, CodeLlama, StarCoder, GPT-2).
"""
import argparse
import json
import os
from pathlib import Path
from transformers import AutoTokenizer
from datasets import Dataset
from tqdm import tqdm
import numpy as np

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="deepseek-ai/deepseek-coder-1.3b-base")
    parser.add_argument("--input", default="data/dedupped")
    parser.add_argument("--output", default="data/tokenized")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--val-split", type=float, default=0.01)
    parser.add_argument("--num-proc", type=int, default=os.cpu_count())
    args = parser.parse_args()
    
    print(f"Loading tokenizer: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Read all JSONL files
    input_files = list(Path(args.input).glob("*.jsonl"))
    print(f"Found {len(input_files)} files")
    
    all_texts = []
    for f in input_files:
        with open(f, "r") as fin:
            for line in fin:
                record = json.loads(line)
                text = record.get("text", "")
                if len(text.strip()) > 50:  # Filter very short
                    all_texts.append(text)
    
    print(f"Total documents: {len(all_texts):,}")
    
    # Create dataset
    dataset = Dataset.from_dict({"text": all_texts})
    
    def tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=args.max_length,
            padding="max_length",
            return_tensors="np",
        )
    
    print("Tokenizing...")
    tokenized = dataset.map(
        tokenize_fn,
        batched=True,
        num_proc=args.num_proc,
        remove_columns=["text"],
        desc="Tokenizing",
    )
    
    # Split train/val
    split = tokenized.train_test_split(test_size=args.val_split, seed=42)
    
    # Save as arrow format (efficient for training)
    split["train"].save_to_disk(output_dir / "train")
    split["test"].save_to_disk(output_dir / "val")
    
    print(f"Train samples: {len(split['train']):,}")
    print(f"Val samples: {len(split['test']):,}")
    print(f"Saved to {output_dir}")

if __name__ == "__main__":
    main()