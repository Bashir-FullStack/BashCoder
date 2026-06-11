# BashCoder Makefile
.PHONY: help install download dedup tokenize train eval serve docker-build docker-train docker-api test clean

# Default target
help:
	@echo "BashCoder - Code LLM Training Pipeline"
	@echo ""
	@echo "Data Pipeline:"
	@echo "  make download      - Download datasets (The Stack, CodeParrot, etc.)"
	@echo "  make dedup         - Deduplicate downloaded data"
	@echo "  make tokenize      - Tokenize for training"
	@echo ""
	@echo "Training:"
	@echo "  make train         - Train 1B model (single GPU)"
	@echo "  make train-multi   - Train with DeepSpeed (multi-GPU)"
	@echo ""
	@echo "Evaluation:"
	@echo "  make eval          - Run HumanEval + MBPP"
	@echo ""
	@echo "Serving:"
	@echo "  make serve         - Start API server"
	@echo ""
	@echo "Docker:"
	@echo "  make docker-build  - Build all images"
	@echo "  make docker-train  - Run training in container"
	@echo "  make docker-api    - Run API in container"
	@echo ""
	@echo "Utils:"
	@echo "  make install       - Install dependencies"
	@echo "  make test          - Run tests"
	@echo "  make clean         - Clean generated files"

# Install dependencies
install:
	pip install -r requirements.txt
	pip install -e .

# Data pipeline
download:
	python scripts/download_datasets.py --source all --output data/raw

dedup:
	python scripts/deduplicate.py --input data/raw --output data/dedupped

tokenize:
	python scripts/tokenize.py --input data/dedupped --output data/tokenized

data: download dedup tokenize

# Training
train:
	python scripts/train.py --config configs/train_1b.yaml

train-multi:
	deepspeed --num_gpus=8 scripts/train.py --config configs/train_1b.yaml --deepspeed configs/ds_zero3.yaml

# Evaluation
eval:
	python src/eval/evaluate.py --model models/final/bashcoder-1b --base deepseek-ai/deepseek-coder-1.3b-base --benchmarks humaneval mbpp

# Serving
serve:
	BASHCODER_MODEL=models/final/bashcoder-1b BASHCODER_BASE_MODEL=deepseek-ai/deepseek-coder-1.3b-base python src/api/server.py

# Docker
docker-build:
	docker build -f deploy/Dockerfile -t bashcoder:latest ..

docker-train:
	docker compose -f deploy/docker-compose.yml up trainer

docker-api:
	docker compose -f deploy/docker-compose.yml up api

docker-data:
	docker compose -f deploy/docker-compose.yml up data-processor

# Testing
test:
	pytest tests/ -v --cov=src

# Cleanup
clean:
	rm -rf data/raw/* data/processed/* data/dedupped/* data/tokenized/*
	rm -rf models/checkpoints/*
	rm -rf __pycache__ src/**/__pycache__
	find . -name "*.pyc" -delete