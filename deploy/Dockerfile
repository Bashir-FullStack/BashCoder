# BashCoder Docker Image
# Multi-stage build for training and inference

FROM nvidia/cuda:12.4.1-devel-ubuntu22.04 AS base

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-dev python3.11-venv \
    git wget curl ca-certificates \
    build-essential cmake ninja-build \
    && rm -rf /var/lib/apt/lists/*

RUN python3.11 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install PyTorch with CUDA 12.4
RUN pip install --upgrade pip && \
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# Install Flash Attention
RUN pip install flash-attn --no-build-isolation

# Install requirements
COPY requirements.txt /tmp/
RUN pip install -r /tmp/requirements.txt

WORKDIR /app
COPY . /app

# Training stage
FROM base AS training
ENV STAGE=training
CMD ["python", "src/training/train.py", "--config", "configs/train_1b.yaml"]

# Inference/API stage
FROM base AS inference
ENV STAGE=inference
EXPOSE 8000
CMD ["python", "src/api/server.py"]

# Development stage
FROM base AS dev
ENV STAGE=dev
CMD ["sleep", "infinity"]