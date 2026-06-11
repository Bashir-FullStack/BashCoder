# BashCoder - Code LLM Training Pipeline

## Project Overview
End-to-end pipeline for training a code-specialized LLM from massive code datasets with deduplication.

## Architecture
```
Data Sources → Extraction → Deduplication → Tokenization → Training → Evaluation → Deployment
```

## Data Sources
- **The Stack v2** (BigCode) - 3TB+ permissively licensed code
- **CodeParrot** - Cleaned GitHub code
- **GitHub Code** - Public repos via GitHub Archive
- **GitLab** - Public projects via API
- **HuggingFace Hub** - Code datasets (codeparrot/github-code, etc.)

## Compute Requirements (Estimated)
| Model Size | GPUs (A100 80GB) | Time | Cost (est.) |
|------------|------------------|------|-------------|
| 1B params  | 8                | 1-2 weeks | $5-10K |
| 7B params  | 32               | 3-4 weeks | $50-80K |
| 34B params | 128+             | 6-8 weeks | $300K+ |

## Quick Start
```bash
# 1. Setup environment
pip install -r requirements.txt

# 2. Download datasets (start with The Stack v2 subset)
python scripts/download_datasets.py --source the-stack --subset python

# 3. Deduplicate
python scripts/deduplicate.py --input data/raw --output data/dedupped

# 4. Tokenize
python scripts/tokenize.py --model deepseek-coder --data data/dedupped

# 5. Train
python src/training/train.py --config configs/train_1b.yaml
```

## Project Structure
```
BashCoder/
├── configs/           # Training configs (YAML)
├── data/
│   ├── raw/           # Downloaded datasets
│   ├── processed/     # Cleaned/normalized
│   ├── dedupped/      # After deduplication
│   └── tokenized/     # Ready for training
├── models/
│   ├── base/          # Base model checkpoints
│   ├── checkpoints/   # Training checkpoints
│   └── final/         # Final merged models
├── src/
│   ├── data_pipeline/ # Extraction, cleaning, dedup
│   ├── training/      # Training loops, distributed
│   ├── eval/          # Evaluation benchmarks
│   ├── inference/     # Inference engine
│   └── api/           # REST/gRPC API
├── scripts/           # CLI entry points
├── notebooks/         # Exploration/analysis
├── tests/             # Unit/integration tests
├── docs/              # Documentation
└── deploy/            # Docker, K8s, serving
```