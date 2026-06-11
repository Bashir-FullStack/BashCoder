#!/usr/bin/env python3
"""
Parallel Orchestrator - Runs 15+ extraction agents concurrently.
Each agent handles one dataset source. Supports HuggingFace, GitLab, BigQuery.
"""
import os
import sys
import json
import time
import argparse
import multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from typing import Dict, List
import threading

sys.path.insert(0, str(Path(__file__).parent))

from dataset_registry import DATASET_REGISTRY, HUGGINGFACE_SOURCES, GITLAB_SOURCES

# Progress tracking
progress_lock = threading.Lock()
progress = {
    "total_samples": 0,
    "total_dupes": 0,
    "completed_sources": 0,
    "failed_sources": 0,
    "start_time": None,
}


def extract_huggingface_task(args):
    """Worker task for HuggingFace dataset extraction."""
    dataset_key, output_dir, max_samples, languages, min_length = args
    cfg = HUGGINGFACE_SOURCES[dataset_key]

    try:
        from datasets import load_dataset
        import hashlib

        output_file = Path(output_dir) / f"{dataset_key}.jsonl"
        seen = set()
        kept = 0
        total = 0

        ds = load_dataset(
            cfg["hf_repo"],
            split=cfg.get("split", "train"),
            streaming=True,
            trust_remote_code=True,
        )

        with open(output_file, "w") as f:
            for item in ds:
                # Extract text
                text = None
                for field in ["text", "content", "code", "code_string", "source_code"]:
                    if field in item and isinstance(item[field], str):
                        text = item[field]
                        break

                if not text or len(text) < min_length:
                    total += 1
                    continue

                # Dedup
                h = hashlib.md5(text.encode()).hexdigest()
                if h in seen:
                    total += 1
                    continue
                seen.add(h)

                # Language filter
                if languages:
                    lang = item.get("language", "unknown")
                    if isinstance(lang, list):
                        lang = lang[0] if lang else "unknown"
                    if lang.lower() not in [l.lower() for l in languages]:
                        total += 1
                        continue

                meta = {"source": dataset_key}
                for key in ["repo_name", "repository", "path", "language", "license"]:
                    if key in item:
                        meta[key] = item[key]

                record = {"text": text, **meta}
                f.write(json.dumps(record) + "\n")
                kept += 1
                total += 1

                if total % 5000 == 0:
                    print(f"  [{dataset_key}] {total:,} processed | {kept:,} kept")

                if max_samples and kept >= max_samples:
                    break

        with progress_lock:
            progress["total_samples"] += kept
            progress["total_dupes"] += total - kept
            progress["completed_sources"] += 1

        print(f"[{dataset_key}] DONE: {kept:,} samples")
        return {"key": dataset_key, "kept": kept, "total": total, "status": "ok"}

    except Exception as e:
        with progress_lock:
            progress["failed_sources"] += 1
        print(f"[{dataset_key}] FAILED: {e}")
        return {"key": dataset_key, "kept": 0, "total": 0, "status": f"error: {e}"}


def extract_gitlab_task(args):
    """Worker task for GitLab extraction."""
    output_dir, max_repos, min_stars = args

    try:
        sys.path.insert(0, str(Path(__file__).parent))
        from gitlab_extractor import GitLabExtractor

        extractor = GitLabExtractor(
            output_dir=output_dir,
            max_repos=max_repos,
            max_files_per_repo=50,
        )
        kept = extractor.extract_top_starred(min_stars=min_stars, max_repos=max_repos or 5000)

        with progress_lock:
            progress["total_samples"] += kept
            progress["completed_sources"] += 1

        return {"key": "gitlab-top-starred", "kept": kept, "status": "ok"}

    except Exception as e:
        with progress_lock:
            progress["failed_sources"] += 1
        print(f"[gitlab] FAILED: {e}")
        return {"key": "gitlab", "kept": 0, "status": f"error: {e}"}


class ParallelOrchestrator:
    """Orchestrate parallel extraction from multiple sources."""

    def __init__(
        self,
        output_dir: str = "data/raw",
        max_samples_per_source: int = 100000,
        max_workers: int = 15,
        languages: list = None,
    ):
        self.output_dir = output_dir
        self.max_samples = max_samples_per_source
        self.max_workers = max_workers
        self.languages = languages
        self.results = []

    def _build_hf_tasks(self) -> List[tuple]:
        """Build HuggingFace extraction tasks."""
        tasks = []
        for key, cfg in HUGGINGFACE_SOURCES.items():
            if cfg.get("priority", 99) <= 3 and cfg.get("token_budget_gb", 0) > 0:
                tasks.append((
                    key,
                    self.output_dir,
                    self.max_samples,
                    self.languages,
                    100,  # min_length
                ))
        return tasks

    def _build_gitlab_tasks(self) -> List[tuple]:
        """Build GitLab extraction tasks."""
        return [(self.output_dir, 5000, 100)]  # output_dir, max_repos, min_stars

    def run(self) -> Dict:
        """Run all extraction tasks in parallel."""
        progress["start_time"] = time.time()

        print("=" * 70)
        print("BASHCODER PARALLEL EXTRACTOR")
        print(f"Output: {self.output_dir}")
        print(f"Max workers: {self.max_workers}")
        print(f"Max samples/source: {self.max_samples:,}")
        print(f"Languages: {self.languages or 'all'}")
        print("=" * 70)

        # Build task lists
        hf_tasks = self._build_hf_tasks()
        gitlab_tasks = self._build_gitlab_tasks()
        total_tasks = len(hf_tasks) + len(gitlab_tasks)

        print(f"\nQueued {total_tasks} extraction tasks:")
        print(f"  HuggingFace: {len(hf_tasks)} datasets")
        print(f"  GitLab: {len(gitlab_tasks)} tasks")
        print()

        all_results = []

        # Run HuggingFace tasks in parallel
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(hf_tasks))) as executor:
            futures = {executor.submit(extract_huggingface_task, task): task for task in hf_tasks}
            for future in as_completed(futures):
                result = future.result()
                all_results.append(result)
                self.results.append(result)

        # Run GitLab tasks
        for task in gitlab_tasks:
            result = extract_gitlab_task(task)
            all_results.append(result)
            self.results.append(result)

        # Final report
        elapsed = time.time() - progress["start_time"]
        print("\n" + "=" * 70)
        print("EXTRACTION COMPLETE")
        print("=" * 70)
        print(f"Time: {elapsed:.1f}s ({elapsed/60:.1f}min)")
        print(f"Sources completed: {progress['completed_sources']}")
        print(f"Sources failed: {progress['failed_sources']}")
        print(f"Total samples: {progress['total_samples']:,}")
        print(f"Total duplicates removed: {progress['total_dupes']:,}")
        print()

        # Save manifest
        manifest = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_seconds": elapsed,
            "total_samples": progress["total_samples"],
            "total_duplicates": progress["total_dupes"],
            "results": all_results,
        }
        manifest_path = Path(self.output_dir) / "extraction_manifest.json"
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"Manifest saved to {manifest_path}")

        return manifest


def main():
    parser = argparse.ArgumentParser(description="Parallel code extraction orchestrator")
    parser.add_argument("--output", default="data/raw", help="Output directory")
    parser.add_argument("--max-samples", type=int, default=100000, help="Max samples per source")
    parser.add_argument("--max-workers", type=int, default=15, help="Max parallel workers")
    parser.add_argument("--languages", nargs="+", default=None, help="Filter by languages")
    parser.add_argument("--list", action="store_true", help="List available sources")
    args = parser.parse_args()

    if args.list:
        from dataset_registry import print_registry_summary
        print_registry_summary()
        return

    orchestrator = ParallelOrchestrator(
        output_dir=args.output,
        max_samples_per_source=args.max_samples,
        max_workers=args.max_workers,
        languages=args.languages,
    )
    orchestrator.run()


if __name__ == "__main__":
    main()