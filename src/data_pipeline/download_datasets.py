#!/usr/bin/env python3
"""
Download massive code datasets from HuggingFace, GitHub, GitLab.
Supports: The Stack v2, CodeParrot, GitHub Code, StarCoder data.
"""
import argparse
import os
from pathlib import Path
from datasets import load_dataset, interleave_datasets
from huggingface_hub import snapshot_download
import json

DATASETS = {
    "the-stack-v2": {
        "repo": "bigcode/the-stack-v2",
        "subset": "python",  # or "all" for 3TB+
        "split": "train",
        "streaming": True,
    },
    "codeparrot": {
        "repo": "codeparrot/github-code",
        "subset": "python",
        "split": "train",
        "streaming": True,
    },
    "starcoder": {
        "repo": "bigcode/starcoderdata",
        "subset": "python",
        "split": "train",
        "streaming": True,
    },
    "github-code": {
        "repo": "codeparrot/github-code-clean",
        "subset": "python",
        "split": "train",
        "streaming": True,
    },
}

def download_dataset(name: str, output_dir: Path, max_samples: int = None, streaming: bool = True):
    """Download a single dataset."""
    cfg = DATASETS[name]
    print(f"Downloading {name}...")
    
    ds = load_dataset(
        cfg["repo"],
        data_dir=cfg["subset"] if cfg["subset"] != "all" else None,
        split=cfg["split"],
        streaming=streaming,
        trust_remote_code=True,
    )
    
    output_file = output_dir / f"{name}.jsonl"
    count = 0
    
    with open(output_file, "w") as f:
        for item in ds:
            if "content" in item:
                text = item["content"]
            elif "code" in item:
                text = item["code"]
            else:
                text = str(item)
            
            record = {
                "text": text,
                "source": name,
                "language": cfg["subset"],
                "repo": item.get("repo_name", item.get("repository", "unknown")),
                "path": item.get("path", "unknown"),
            }
            f.write(json.dumps(record) + "\n")
            count += 1
            
            if count % 10000 == 0:
                print(f"  {count} samples...")
            if max_samples and count >= max_samples:
                break
    
    print(f"Saved {count} samples to {output_file}")
    return count

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=list(DATASETS.keys()) + ["all"], default="the-stack-v2")
    parser.add_argument("--subset", default="python")
    parser.add_argument("--output", default="data/raw")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--streaming", action="store_true", default=True)
    args = parser.parse_args()
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    sources = list(DATASETS.keys()) if args.source == "all" else [args.source]
    total = 0
    
    for src in sources:
        if args.subset != "python":
            DATASETS[src]["subset"] = args.subset
        total += download_dataset(src, output_dir, args.max_samples, args.streaming)
    
    print(f"\nTotal samples: {total}")

if __name__ == "__main__":
    main()