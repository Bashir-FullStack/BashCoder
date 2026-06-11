#!/usr/bin/env python3
"""
BashCoder Master Extraction Script
Runs all 15 extraction agents in parallel across GitHub, GitLab, HuggingFace.
"""
import sys
import argparse
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src" / "data_pipeline"))

from dataset_registry import print_registry_summary
from parallel_extractor import ParallelOrchestrator
from cross_source_dedup import CrossSourceDeduplicator


def main():
    parser = argparse.ArgumentParser(description="BashCoder Full Extraction Pipeline")
    parser.add_argument("--output", default="data/raw", help="Raw output directory")
    parser.add_argument("--dedup-output", default="data/dedupped", help="Dedup output directory")
    parser.add_argument("--max-samples", type=int, default=100000, help="Max samples per source")
    parser.add_argument("--max-workers", type=int, default=15, help="Parallel extraction workers")
    parser.add_argument("--languages", nargs="+", default=None, help="Language filter")
    parser.add_argument("--step", choices=["extract", "dedup", "all"], default="all")
    parser.add_argument("--list", action="store_true", help="List datasets only")
    args = parser.parse_args()

    if args.list:
        print_registry_summary()
        return

    start = time.time()

    # Step 1: Extract
    if args.step in ["extract", "all"]:
        print("\n" + "=" * 70)
        print("STEP 1: PARALLEL EXTRACTION (15 agents)")
        print("=" * 70)

        orchestrator = ParallelOrchestrator(
            output_dir=args.output,
            max_samples_per_source=args.max_samples,
            max_workers=args.max_workers,
            languages=args.languages,
        )
        orchestrator.run()

    # Step 2: Deduplicate
    if args.step in ["dedup", "all"]:
        print("\n" + "=" * 70)
        print("STEP 2: CROSS-SOURCE DEDUPLICATION")
        print("=" * 70)

        dedup = CrossSourceDeduplicator(
            input_dir=args.output,
            output_dir=args.dedup_output,
            threshold=0.85,
            num_perm=128,
            workers=args.max_workers,
        )
        dedup.deduplicate_all()

    elapsed = time.time() - start
    print(f"\nTotal pipeline time: {elapsed:.1f}s ({elapsed/60:.1f}min)")


if __name__ == "__main__":
    main()