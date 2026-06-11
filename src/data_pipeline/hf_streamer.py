#!/usr/bin/env python3
"""
HuggingFace Dataset Streamer - Extracts code from massive HF datasets.
Supports The Stack v2, StarCoder, CodeParrot, and 15+ more.
Streaming mode = download as you go, no disk space needed for full dataset.
"""
import os
import json
import hashlib
import time
import argparse
from pathlib import Path
from typing import Iterator, Dict, Any, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing as mp

try:
    from datasets import load_dataset
    HAS_DATASETS = True
except ImportError:
    HAS_DATASETS = False

from dataset_registry import DATASET_REGISTRY, HUGGINGFACE_SOURCES


class HuggingFaceStreamer:
    """Stream and extract code from HuggingFace datasets."""

    def __init__(self, output_dir: str = "data/raw", max_samples: int = None):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_samples = max_samples
        self.seen_hashes = set()
        self.stats = {}

    def _hash_text(self, text: str) -> str:
        """Fast hash for dedup."""
        return hashlib.md5(text.encode()).hexdigest()

    def _stream_dataset(self, repo: str, split: str = "train", data_dir: str = None) -> Iterator[Dict]:
        """Stream a single HuggingFace dataset."""
        if not HAS_DATASETS:
            raise ImportError("pip install datasets")

        kwargs = {"repo": repo, "split": split, "streaming": True, "trust_remote_code": True}
        if data_dir:
            kwargs["data_dir"] = data_dir

        ds = load_dataset(**kwargs)
        for item in ds:
            yield item

    def _extract_text(self, item: Dict, source: str) -> Optional[str]:
        """Extract code text from various dataset formats."""
        # Common field names for code content
        for field in ["text", "content", "code", "code_string", "source_code"]:
            if field in item and isinstance(item[field], str):
                return item[field]
        return None

    def _extract_metadata(self, item: Dict, source: str) -> Dict:
        """Extract metadata from item."""
        meta = {"source": source}
        for key in ["repo_name", "repository", "path", "language", "license", "size", "file_name"]:
            if key in item:
                meta[key] = item[key]
        return meta

    def stream_and_save(
        self,
        dataset_key: str,
        languages: list = None,
        min_length: int = 100,
        max_length: int = 100000,
    ) -> int:
        """Stream a dataset and save to JSONL with dedup."""
        if dataset_key not in HUGGINGFACE_SOURCES:
            raise ValueError(f"Not a HuggingFace dataset: {dataset_key}")

        cfg = HUGGINGFACE_SOURCES[dataset_key]
        repo = cfg["hf_repo"]
        split = cfg.get("split", "train")
        output_file = self.output_dir / f"{dataset_key}.jsonl"

        print(f"Streaming {cfg['name']} from {repo}...")
        count = 0
        kept = 0

        with open(output_file, "w") as f:
            try:
                for item in self._stream_dataset(repo, split):
                    text = self._extract_text(item, dataset_key)
                    if not text or len(text) < min_length:
                        continue
                    if len(text) > max_length:
                        text = text[:max_length]

                    # Exact dedup
                    h = self._hash_text(text)
                    if h in self.seen_hashes:
                        count += 1
                        continue
                    self.seen_hashes.add(h)

                    # Language filter
                    if languages:
                        item_lang = item.get("language", "unknown")
                        if isinstance(item_lang, list):
                            item_lang = item_lang[0] if item_lang else "unknown"
                        if item_lang.lower() not in [l.lower() for l in languages]:
                            count += 1
                            continue

                    meta = self._extract_metadata(item, dataset_key)
                    record = {"text": text, **meta}
                    f.write(json.dumps(record) + "\n")
                    kept += 1
                    count += 1

                    if count % 10000 == 0:
                        print(f"  Processed {count:,} | Kept {kept:,} | Dedup rate: {count-kept:,}")

                    if self.max_samples and kept >= self.max_samples:
                        break

            except Exception as e:
                print(f"  Error: {e}")

        self.stats[dataset_key] = {"processed": count, "kept": kept, "duplicates": count - kept}
        print(f"  Done: {kept:,} samples saved to {output_file}")
        return kept

    def stream_all_priority1(self, languages: list = None) -> int:
        """Stream all priority 1 datasets."""
        total = 0
        for key, cfg in HUGGINGFACE_SOURCES.items():
            if cfg.get("priority") == 1:
                total += self.stream_and_save(key, languages=languages)
        return total

    def print_stats(self):
        """Print extraction statistics."""
        print("\n" + "=" * 60)
        print("EXTRACTION STATISTICS")
        print("=" * 60)
        for key, stats in self.stats.items():
            print(f"  {key}: {stats['kept']:,} kept / {stats['processed']:,} total ({stats['duplicates']:,} dupes)")
        total_kept = sum(s["kept"] for s in self.stats.values())
        total_dupes = sum(s["duplicates"] for s in self.stats.values())
        print(f"\n  TOTAL: {total_kept:,} samples | {total_dupes:,} duplicates removed")


def main():
    parser = argparse.ArgumentParser(description="Stream code from HuggingFace datasets")
    parser.add_argument("--datasets", nargs="+", default=["the-stack-v2"], help="Dataset keys to stream")
    parser.add_argument("--all", action="store_true", help="Stream all priority 1 datasets")
    parser.add_argument("--languages", nargs="+", default=None, help="Filter by languages")
    parser.add_argument("--output", default="data/raw", help="Output directory")
    parser.add_argument("--max-samples", type=int, default=None, help="Max samples per dataset")
    parser.add_argument("--min-length", type=int, default=100, help="Min code length")
    parser.add_argument("--list", action="store_true", help="List available datasets")
    args = parser.parse_args()

    if args.list:
        from dataset_registry import print_registry_summary
        print_registry_summary()
        return

    streamer = HuggingFaceStreamer(args.output, args.max_samples)

    if args.all:
        streamer.stream_all_priority1(args.languages)
    else:
        for ds in args.datasets:
            streamer.stream_and_save(ds, args.languages, args.min_length)

    streamer.print_stats()


if __name__ == "__main__":
    main()