@echo off
REM BashCoder Quick Start Script for Windows
REM Run this to set up and start the full pipeline

echo 🚀 BashCoder Quick Start
echo ========================

REM Check prerequisites
echo Checking prerequisites...
python --version >nul 2>&1 || (echo Python required & exit /b 1)
nvidia-smi >nul 2>&1 && echo GPU detected || echo No GPU detected - training will be slow

REM Setup venv
if not exist venv (
    echo Creating virtual environment...
    python -m venv venv
)

call venv\Scripts\activate.bat
pip install --upgrade pip
pip install -r requirements.txt

REM Check if data exists
if not exist data\raw (
    echo Downloading datasets (this will take a while)...
    python scripts\download_datasets.py --source the-stack-v2 --subset python --max-samples 100000 --output data\raw
)

REM Deduplicate
if not exist data\dedupped (
    echo Deduplicating...
    python scripts\deduplicate.py --input data\raw --output data\dedupped
)

REM Tokenize
if not exist data\tokenized (
    echo Tokenizing...
    python scripts\tokenize.py --input data\dedupped --output data\tokenized --model deepseek-ai/deepseek-coder-1.3b-base
)

REM Train (quick test with 1 epoch)
echo Starting training (test run - 1 epoch)...
python scripts\train.py --config configs\train_1b.yaml

echo ✅ Quick start complete!
echo.
echo Next steps:
echo   - Check models\checkpoints\bashcoder-1b for checkpoints
echo   - Run evaluation: python src\eval\evaluate.py --model models\final\bashcoder-1b --base deepseek-ai/deepseek-coder-1.3b-base
echo   - Start API: python src\api\server.py