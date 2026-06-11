"""Tests for inference engine"""
import pytest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

def test_model_load():
    from inference.engine import BashCoderInference
    assert BashCoderInference is not None

def test_tokenizer_load():
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/deepseek-coder-1.3b-base", trust_remote_code=True)
    assert tokenizer is not None
    assert tokenizer.pad_token is not None

if __name__ == "__main__":
    test_model_load()
    test_tokenizer_load()
    print("Inference tests passed!")