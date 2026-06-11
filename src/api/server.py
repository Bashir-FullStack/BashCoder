#!/usr/bin/env python3
"""
FastAPI server for BashCoder.
Endpoints: /generate, /chat, /complete, /health
"""
import os
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from contextlib import asynccontextmanager
import json

from inference.engine import BashCoderInference, load_model

# Global model instance
model: Optional[BashCoderInference] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    model_path = os.getenv("BASHCODER_MODEL", "models/final/bashcoder-1b")
    base_model = os.getenv("BASHCODER_BASE_MODEL", None)
    model = load_model(model_path, base_model=base_model)
    print("API server ready")
    yield
    print("Shutting down")

app = FastAPI(
    title="BashCoder API",
    description="Code generation and completion API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = Field(512, ge=1, le=2048)
    temperature: float = Field(0.2, ge=0.0, le=2.0)
    top_p: float = Field(0.95, ge=0.0, le=1.0)
    top_k: int = Field(50, ge=1, le=100)
    repetition_penalty: float = Field(1.1, ge=1.0, le=2.0)
    stream: bool = False

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    max_new_tokens: int = Field(512, ge=1, le=2048)
    temperature: float = Field(0.2, ge=0.0, le=2.0)
    top_p: float = Field(0.95, ge=0.0, le=1.0)

class CompleteRequest(BaseModel):
    prefix: str
    suffix: str = ""
    max_new_tokens: int = Field(256, ge=1, le=1024)
    temperature: float = Field(0.2, ge=0.0, le=2.0)

class GenerateResponse(BaseModel):
    generated_text: str
    tokens_generated: int
    model: str = "bashcoder"

@app.get("/health")
async def health():
    return {"status": "healthy", "model_loaded": model is not None}

@app.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest):
    if model is None:
        raise HTTPException(503, "Model not loaded")
    
    try:
        result = model.generate(
            request.prompt,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            repetition_penalty=request.repetition_penalty,
            stream=request.stream,
        )
        
        if request.stream:
            # Streaming response would need StreamingResponse
            return {"generated_text": "", "tokens_generated": 0, "error": "Streaming not implemented in this endpoint"}
        
        tokens = len(model.tokenizer.encode(result)) if hasattr(model, 'tokenizer') else 0
        return GenerateResponse(generated_text=result, tokens_generated=tokens)
    except Exception as e:
        raise HTTPException(500, str(e))

@app.post("/chat", response_model=GenerateResponse)
async def chat(request: ChatRequest):
    if model is None:
        raise HTTPException(503, "Model not loaded")
    
    try:
        messages = [{"role": m.role, "content": m.content} for m in request.messages]
        result = model.chat(messages, max_new_tokens=request.max_new_tokens, temperature=request.temperature, top_p=request.top_p)
        tokens = len(model.tokenizer.encode(result))
        return GenerateResponse(generated_text=result, tokens_generated=tokens)
    except Exception as e:
        raise HTTPException(500, str(e))

@app.post("/complete", response_model=GenerateResponse)
async def complete(request: CompleteRequest):
    if model is None:
        raise HTTPException(503, "Model not loaded")
    
    try:
        result = model.complete_code(request.prefix, request.suffix, max_new_tokens=request.max_new_tokens, temperature=request.temperature)
        tokens = len(model.tokenizer.encode(result))
        return GenerateResponse(generated_text=result, tokens_generated=tokens)
    except Exception as e:
        raise HTTPException(500, str(e))

if __name__ == "__main__":
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", 8000)),
        workers=1,
        log_level="info",
    )