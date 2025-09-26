# main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
import torch
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM

app = FastAPI(title="LLM API Server")

MODEL_NAME = os.environ.get("MODEL_NAME", "gpt2")
# Optionally set HUGGINGFACEHUB_API_TOKEN in env if private model
HF_TOKEN = os.environ.get("HUGGINGFACEHUB_API_TOKEN", None)

# Choose device for pipeline: 0 for first GPU, -1 for CPU
device = 0 if torch.cuda.is_available() else -1

# Lazy-load / single global pipeline to avoid reloading per request
print(f"Loading model: {MODEL_NAME} on device: {'cuda' if device == 0 else 'cpu'}")
try:
    generator = pipeline(
        "text-generation",
        model=MODEL_NAME,
        tokenizer=MODEL_NAME,
        device=device,
        trust_remote_code=True  # sometimes needed for community repos
    )
except Exception as e:
    # Provide a helpful message if model load fails
    raise RuntimeError(f"Failed to load model {MODEL_NAME}: {e}")

class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 64
    temperature: float = 0.7
    top_k: int = 50
    top_p: float = 0.95
    do_sample: bool = True
    num_return_sequences: int = 1

@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "device": "cuda" if device == 0 else "cpu"}

@app.post("/generate")
def generate(req: GenerateRequest):
    try:
        out = generator(
            req.prompt,
            max_new_tokens=req.max_new_tokens,
            temperature=0.7,
            top_k=50,
            top_p=0.9,
            do_sample=True,
            num_return_sequences=req.num_return_sequences,
        )
        generated_texts = []
        for item in out:
            full = item.get("generated_text", "")
            # If model echoes prompt at the beginning, remove the prompt prefix (if present)
            if full.startswith(req.prompt):
                new_text = full[len(req.prompt):].lstrip("\n ").rstrip()
            else:
                new_text = full
            generated_texts.append(new_text)
        return {"generated_texts": generated_texts}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))