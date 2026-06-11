#!/bin/bash
# BashCoder Full Pipeline Runner
# Usage: bash run.sh [command]
# Commands: data | train | eval | serve | all

set -e

CMD=${1:-help}

case $CMD in
    data)
        echo "=== Downloading datasets ==="
        python scripts/download_datasets.py --source all --output data/raw
        echo "=== Deduplicating ==="
        python scripts/deduplicate.py --input data/raw --output data/dedupped
        echo "=== Tokenizing ==="
        python scripts/tokenize.py --input data/dedupped --output data/tokenized
        ;;
    train)
        echo "=== Training ==="
        python scripts/train.py --config configs/train_1b.yaml
        ;;
    train-multi)
        echo "=== Multi-GPU Training ==="
        deepspeed --num_gpus=$(nvidia-smi -L | wc -l) scripts/train.py --config configs/train_1b.yaml --deepspeed configs/ds_zero3.yaml
        ;;
    eval)
        echo "=== Evaluating ==="
        python src/eval/evaluate.py --model models/final/bashcoder-1b --base deepseek-ai/deepseek-coder-1.3b-base --benchmarks humaneval mbpp
        ;;
    serve)
        echo "=== Starting API ==="
        python src/api/server.py
        ;;
    test)
        echo "=== Running tests ==="
        pytest tests/ -v
        ;;
    all)
        echo "=== Full Pipeline ==="
        $0 data
        $0 train
        $0 eval
        ;;
    *)
        echo "Usage: bash run.sh [data|train|train-multi|eval|serve|test|all]"
        ;;
esac