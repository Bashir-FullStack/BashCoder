#!/usr/bin/env python3
"""
Evaluation suite for BashCoder.
Benchmarks: HumanEval, MBPP, CodeXGLUE, DS-1000, MultiPL-E.
"""
import argparse
import json
import os
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch
from datasets import load_dataset
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

HUMANEVAL_PROMPT = """{prompt}

# Your solution here:
"""

def generate_completion(model, tokenizer, prompt, max_new_tokens=512, temperature=0.2):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=0.95,
            do_sample=temperature > 0,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    generated = outputs[0][inputs.input_ids.shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True)

def evaluate_humaneval(model, tokenizer, output_dir: Path, num_samples: int = None):
    """Evaluate on HumanEval."""
    ds = load_dataset("openai_humaneval", split="test")
    if num_samples:
        ds = ds.select(range(min(num_samples, len(ds))))
    
    results = []
    for item in tqdm(ds, desc="HumanEval"):
        prompt = HUMANEVAL_PROMPT.format(prompt=item["prompt"])
        completion = generate_completion(model, tokenizer, prompt)
        
        results.append({
            "task_id": item["task_id"],
            "prompt": item["prompt"],
            "canonical_solution": item["canonical_solution"],
            "completion": completion,
            "test": item["test"],
            "entry_point": item["entry_point"],
        })
    
    output_file = output_dir / "humaneval_results.jsonl"
    with open(output_file, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    
    print(f"HumanEval results saved to {output_file}")
    return results

def evaluate_mbpp(model, tokenizer, output_dir: Path, num_samples: int = None):
    """Evaluate on MBPP."""
    ds = load_dataset("mbpp", split="test")
    if num_samples:
        ds = ds.select(range(min(num_samples, len(ds))))
    
    results = []
    for item in tqdm(ds, desc="MBPP"):
        prompt = f"""# {item["text"]}
def {item["code"].split("def ")[1].split("(")[0]}():\n    \"\"\"{item["text"]}\"\"\"
    # Your code here
"""
        completion = generate_completion(model, tokenizer, prompt)
        
        results.append({
            "task_id": item["task_id"],
            "prompt": item["text"],
            "reference": item["code"],
            "completion": completion,
            "test_list": item["test_list"],
        })
    
    output_file = output_dir / "mbpp_results.jsonl"
    with open(output_file, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to fine-tuned model")
    parser.add_argument("--base", default=None, help="Base model (for LoRA)")
    parser.add_argument("--output", default="eval_results")
    parser.add_argument("--benchmarks", nargs="+", default=["humaneval", "mbpp"])
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.2)
    args = parser.parse_args()
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    
    if args.base:
        base = AutoModelForCausalLM.from_pretrained(
            args.base, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
        )
        model = PeftModel.from_pretrained(base, args.model)
        model = model.merge_and_unload()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
        )
    
    model.eval()
    
    for bench in args.benchmarks:
        if bench == "humaneval":
            evaluate_humaneval(model, tokenizer, output_dir, args.num_samples)
        elif bench == "mbpp":
            evaluate_mbpp(model, tokenizer, output_dir, args.num_samples)
        else:
            print(f"Unknown benchmark: {bench}")
    
    print("Evaluation complete!")

if __name__ == "__main__":
    main()