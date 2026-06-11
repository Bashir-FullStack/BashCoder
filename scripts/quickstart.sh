#!/bin/bash
# BashCoder Quick Start Script
# Run this to set up and start the full pipeline

set -e

echo "🚀 BashCoder Quick Start"
echo "========================"

# Check prerequisites
echo "Checking prerequisites..."
command -v python3 >/dev/null 2>&1 || { echo "Python 3 required"; exit 1; }
command -v nvidia-smi >/dev/null 2>&1 && echo "GPU detected: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)" || echo "No GPU detected - training will be slow"

# Setup venv
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Check if data exists
if [ ! -d "data/raw" ] || [ -z "$(ls -A data/raw)" ]; then
    echo "Downloading datasets (this will take a while)..."
    python scripts/download_datasets.py --source the-stack-v2 --subset python --max-samples 100000 --output data/raw
fi

# Deduplicate
if [ ! -d "data/dedupped" ] || [ -z "$(ls -A data/dedupped)" ]; then
    echo "Deduplicating..."
    python scripts/deduplicate.py --input data/raw --output data/dedupped
fi

# Tokenize
if [ ! -d "data/tokenized" ] || [ -z "$(ls -A data/tokenized)" ]; then
    echo "Tokenizing..."
    python scripts/tokenize.py --input data/dedupped --output data/tokenized --model deepseek-ai/deepseek-coder-1.3b-base
fi

# Train (quick test with 1 epoch)
echo "Starting training (test run - 1 epoch)..."
python scripts/train.py --config configs/train_1b.yaml

echo "✅ Quick start complete!"
echo ""
echo "Next steps:"
echo "  - Check models/checkpoints/bashcoder-1b for checkpoints"
echo "  - Run evaluation: python src/eval/evaluate.py --model models/final/bashcoder-1b --base deepseek-ai/deepseek-coder-1.3b-base"
echo "  - Start API: python src/api/server.py"