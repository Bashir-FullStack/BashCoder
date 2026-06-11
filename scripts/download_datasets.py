#!/usr/bin/env python3
"""
CLI entry point for dataset downloading.
"""
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data_pipeline.download_datasets import main

if __name__ == "__main__":
    main()