"""Tests for data pipeline"""
import pytest
import tempfile
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data_pipeline.deduplicate import CodeDeduplicator

def test_exact_deduplication():
    dedup = CodeDeduplicator()
    text1 = "def foo(): return 1"
    text2 = "def foo(): return 1"  # Exact duplicate
    text3 = "def bar(): return 2"
    
    assert not dedup.is_duplicate(text1, "doc1")
    assert dedup.is_duplicate(text2, "doc2")  # Should be detected
    assert not dedup.is_duplicate(text3, "doc3")

def test_minhash_deduplication():
    dedup = CodeDeduplicator(threshold=0.9)
    text1 = "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)"
    text2 = "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)"  # Near duplicate
    
    assert not dedup.is_duplicate(text1, "doc1")
    assert dedup.is_duplicate(text2, "doc2")

if __name__ == "__main__":
    test_exact_deduplication()
    test_minhash_deduplication()
    print("All tests passed!")