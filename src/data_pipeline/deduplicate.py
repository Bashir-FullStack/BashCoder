#!/usr/bin/env python3
"""
Massive-scale code deduplication using MinHash LSH.
Removes exact and near-duplicates across all data sources.
"""
import argparse
import os
import json
import hashlib
from pathlib import Path
from datasketch import MinHash, MinHashLSH
from datasketch.minhash import HashFunction
import xxhash
from tqdm import tqdm
import multiprocessing as mp

# Custom hash for speed
def xxh64_hash(data: bytes, seed: int = 0) -> int:
    return xxhash.xxh64(data, seed=seed).intdigest()

class CodeDeduplicator:
    def __init__(self, num_perm: int = 128, threshold: float = 0.85, ngram: int = 5):
        self.num_perm = num_perm
        self.threshold = threshold
        self.ngram = ngram
        self.lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
        self.seen_hashes = set()  # Exact dedup
        self.minhashes = {}  # Store for later analysis
    
    def get_ngrams(self, text: str):
        """Generate character n-grams."""
        text = " ".join(text.split())  # Normalize whitespace
        return [text[i:i+self.ngram] for i in range(len(text) - self.ngram + 1)]
    
    def compute_minhash(self, text: str) -> MinHash:
        """Compute MinHash for text."""
        m = MinHash(num_perm=self.num_perm, hashfunc=xxh64_hash)
        for ngram in self.get_ngrams(text):
            m.update(ngram.encode("utf-8"))
        return m
    
    def exact_hash(self, text: str) -> str:
        """Fast exact duplicate detection."""
        return xxhash.xxh64(text.encode()).hexdigest()
    
    def is_duplicate(self, text: str, doc_id: str) -> bool:
        """Check if text is duplicate (exact or near)."""
        # Exact match
        exact_h = self.exact_hash(text)
        if exact_h in self.seen_hashes:
            return True
        self.seen_hashes.add(exact_h)
        
        # Near-duplicate via MinHash LSH
        mh = self.compute_minhash(text)
        matches = self.lsh.query(mh)
        if matches:
            return True
        
        self.lsh.insert(doc_id, mh)
        self.minhashes[doc_id] = mh
        return False

def process_file(args):
    """Process a single JSONL file."""
    input_file, output_file, num_perm, threshold, ngram = args
    deduplicator = CodeDeduplicator(num_perm, threshold, ngram)
    
    kept = 0
    removed = 0
    
    with open(input_file, "r") as fin, open(output_file, "w") as fout:
        for line in fin:
            record = json.loads(line)
            text = record.get("text", "")
            doc_id = f"{record.get('source', 'unknown')}_{record.get('path', kept)}"
            
            if not deduplicator.is_duplicate(text, doc_id):
                fout.write(line)
                kept += 1
            else:
                removed += 1
    
    return {"file": input_file, "kept": kept, "removed": removed}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw")
    parser.add_argument("--output", default="data/dedupped")
    parser.add_argument("--num-perm", type=int, default=128)
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument("--ngram", type=int, default=5)
    parser.add_argument("--workers", type=int, default=mp.cpu_count())
    args = parser.parse_args()
    
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    files = list(input_dir.glob("*.jsonl"))
    print(f"Found {len(files)} files to deduplicate")
    
    # Process each file (can also merge first for cross-file dedup)
    tasks = [(f, output_dir / f.name, args.num_perm, args.threshold, args.ngram) for f in files]
    
    with mp.Pool(args.workers) as pool:
        results = list(tqdm(pool.imap(process_file, tasks), total=len(tasks)))
    
    total_kept = sum(r["kept"] for r in results)
    total_removed = sum(r["removed"] for r in results)
    
    print(f"\nDeduplication complete:")
    print(f"  Kept: {total_kept:,}")
    print(f"  Removed: {total_removed:,}")
    print(f"  Reduction: {total_removed/(total_kept+total_removed)*100:.1f}%")

if __name__ == "__main__":
    main()