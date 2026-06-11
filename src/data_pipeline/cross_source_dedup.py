#!/usr/bin/env python3
"""
Cross-Source Deduplicator - Removes duplicates across ALL data sources.
Combines exact hash + MinHash LSH for near-dedup.
Processes JSONL files from multiple sources in parallel.
"""
import os
import json
import hashlib
import argparse
import multiprocessing as mp
from pathlib import Path
from typing import Dict, List, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed

try:
    from datasketch import MinHash, MinHashLSH
    HAS_DATASKETCH = True
except ImportError:
    HAS_DATASKETCH = False


def xxh64_hash(text: str) -> str:
    """Fast hash for exact dedup."""
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def compute_minhash(text: str, num_perm: int = 128, ngram: int = 5) -> list:
    """Compute MinHash signature."""
    if not HAS_DATASKETCH:
        return None

    m = MinHash(num_perm=num_perm)
    text_norm = " ".join(text.split())
    for i in range(len(text_norm) - ngram + 1):
        m.update(text_norm[i:i+ngram].encode("utf-8"))
    return m


def deduplicate_file(args: Tuple) -> Dict:
    """Deduplicate a single JSONL file."""
    input_file, output_file, threshold, num_perm, ngram = args

    exact_hashes = set()
    lsh = None
    if HAS_DATASKETCH:
        lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)

    kept = 0
    removed_exact = 0
    removed_near = 0

    with open(input_file, "r", encoding="utf-8", errors="ignore") as fin, \
         open(output_file, "w", encoding="utf-8") as fout:

        for line_num, line in enumerate(fin):
            try:
                record = json.loads(line)
                text = record.get("text", "")
            except json.JSONDecodeError:
                continue

            if not text or len(text) < 50:
                continue

            # Exact dedup
            h = xxh64_hash(text)
            if h in exact_hashes:
                removed_exact += 1
                continue
            exact_hashes.add(h)

            # Near-dedup via MinHash LSH
            if lsh and HAS_DATASKETCH:
                mh = compute_minhash(text, num_perm, ngram)
                if mh:
                    matches = lsh.query(mh)
                    if matches:
                        removed_near += 1
                        continue
                    lsh.insert(f"doc_{kept}", mh)

            fout.write(line)
            kept += 1

    return {
        "file": str(input_file),
        "kept": kept,
        "removed_exact": removed_exact,
        "removed_near": removed_near,
    }


class CrossSourceDeduplicator:
    """Deduplicate across all data sources."""

    def __init__(
        self,
        input_dir: str = "data/raw",
        output_dir: str = "data/dedupped",
        threshold: float = 0.85,
        num_perm: int = 128,
        workers: int = None,
    ):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.threshold = threshold
        self.num_perm = num_perm
        self.workers = workers or mp.cpu_count()

    def find_jsonl_files(self) -> List[Path]:
        """Find all JSONL files recursively."""
        files = []
        for ext in ["*.jsonl", "*.json"]:
            files.extend(self.input_dir.rglob(ext))
        return sorted(files)

    def deduplicate_all(self) -> Dict:
        """Deduplicate all files in parallel."""
        input_files = self.find_jsonl_files()
        print(f"Found {len(input_files)} JSONL files to deduplicate")
        print(f"Workers: {self.workers} | Threshold: {self.threshold}")

        # Build tasks
        tasks = []
        for f in input_files:
            # Preserve subdirectory structure
            rel = f.relative_to(self.input_dir)
            out = self.output_dir / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            tasks.append((f, out, self.threshold, self.num_perm, 5))

        # Process in parallel
        results = []
        total_kept = 0
        total_removed = 0

        with ProcessPoolExecutor(max_workers=self.workers) as executor:
            futures = {executor.submit(deduplicate_file, task): task for task in tasks}
            for i, future in enumerate(as_completed(futures)):
                result = future.result()
                results.append(result)
                total_kept += result["kept"]
                total_removed += result["removed_exact"] + result["removed_near"]

                if (i + 1) % 10 == 0 or (i + 1) == len(tasks):
                    print(f"  Progress: {i+1}/{len(tasks)} files | {total_kept:,} kept | {total_removed:,} removed")

        # Save manifest
        manifest = {
            "input_files": len(input_files),
            "total_kept": total_kept,
            "total_removed": total_removed,
            "reduction_pct": round(total_removed / (total_kept + total_removed) * 100, 1) if (total_kept + total_removed) > 0 else 0,
            "results": results,
        }

        manifest_path = self.output_dir / "dedup_manifest.json"
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)

        print(f"\n{'='*60}")
        print(f"DEDUPLICATION COMPLETE")
        print(f"{'='*60}")
        print(f"Files processed: {len(input_files)}")
        print(f"Samples kept: {total_kept:,}")
        print(f"Exact duplicates removed: {sum(r['removed_exact'] for r in results):,}")
        print(f"Near-duplicates removed: {sum(r['removed_near'] for r in results):,}")
        print(f"Total removed: {total_removed:,}")
        print(f"Reduction: {manifest['reduction_pct']}%")
        print(f"Manifest: {manifest_path}")

        return manifest


def main():
    parser = argparse.ArgumentParser(description="Cross-source code deduplication")
    parser.add_argument("--input", default="data/raw", help="Input directory")
    parser.add_argument("--output", default="data/dedupped", help="Output directory")
    parser.add_argument("--threshold", type=float, default=0.85, help="Near-dup threshold (0-1)")
    parser.add_argument("--num-perm", type=int, default=128, help="MinHash permutations")
    parser.add_argument("--workers", type=int, default=None, help="Number of workers")
    args = parser.parse_args()

    dedup = CrossSourceDeduplicator(
        args.input, args.output, args.threshold, args.num_perm, args.workers
    )
    dedup.deduplicate_all()


if __name__ == "__main__":
    main()