#!/usr/bin/env python3
"""
CLI entry point for deduplication.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data_pipeline.deduplicate import main

if __name__ == "__main__":
    main()