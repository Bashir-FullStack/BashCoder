#!/usr/bin/env python3
"""
High-performance inference engine for BashCoder.
Supports vLLM, TensorRT-LLM, and standard HF generation.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from peft import PeftModel
from threading import Thread
from typing import Generator, List, Dict, Optional
import json

class BashCoderInference:
    def __init__(
        self,
        model_path: str,
        base_model: str = None,
        device: str = "cuda",
        torch_dtype: str = "bfloat16",
        use_flash_attn: bool = True,
        max_seq_len: int = 4096,
    ):
        self.device = device
        self.max_seq_len = max_seq_len
        
        print(f"Loading model from {model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True, use_fast=True
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        dtype = getattr(torch, torch_dtype)
        
        if base_model:
            # Load base + LoRA
            base = AutoModelForCausalLM.from_pretrained(
                base_model,
                torch_dtype=dtype,
                trust_remote_code=True,
                device_map="auto",
                use_flash_attention_2=use_flash_attn,
            )
            self.model = PeftModel.from_pretrained(base, model_path)
            self.model = self.model.merge_and_unload()
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=dtype,
                trust_remote_code=True,
                device_map="auto",
                use_flash_attention_2=use_flash_attn,
            )
        
        self.model.eval()
        print("Model loaded successfully")
    
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.2,
        top_p: float = 0.95,
        top_k: int = 50,
        repetition_penalty: float = 1.1,
        stream: bool = False,
    ) -> str | Generator[str, None, None]:
        """Generate code completion."""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        input_len = inputs.input_ids.shape[1]
        
        if stream:
            streamer = TextIteratorStreamer(
                self.tokenizer, skip_prompt=True, skip_special_tokens=True
            )
            generation_kwargs = dict(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                do_sample=temperature > 0,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                streamer=streamer,
            )
            thread = Thread(target=self.model.generate, kwargs=generation_kwargs)
            thread.start()
            return streamer
        else:
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=repetition_penalty,
                    do_sample=temperature > 0,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            generated = outputs[0][input_len:]
            return self.tokenizer.decode(generated, skip_special_tokens=True)
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """Chat-style completion with conversation history."""
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return self.generate(prompt, **kwargs)
    
    def complete_code(self, prefix: str, suffix: str = "", **kwargs) -> str:
        """Infill-style code completion (prefix-suffix)."""
        if hasattr(self.tokenizer, "fill_template"):
            prompt = self.tokenizer.fill_template(prefix, suffix)
        else:
            prompt = f"<fim_prefix>{prefix}<fim_suffix>{suffix}<fim_middle>"
        return self.generate(prompt, **kwargs)


def load_model(model_path: str, **kwargs) -> BashCoderInference:
    """Factory function."""
    return BashCoderInference(model_path, **kwargs)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--base", default=None)
    parser.add_argument("--prompt", default="def fibonacci(n):")
    args = parser.parse_args()
    
    engine = BashCoderInference(args.model, base_model=args.base)
    result = engine.generate(args.prompt)
    print(result)