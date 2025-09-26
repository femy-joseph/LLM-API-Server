# run_model.py
import os
import torch
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = os.environ.get("MODEL_NAME", "distilgpt2")
print("Torch:", torch.__version__, "CUDA available:", torch.cuda.is_available())
print("Loading", MODEL_NAME)
generator = pipeline("text-generation", model=MODEL_NAME, tokenizer=MODEL_NAME, device=-1, trust_remote_code=True)
print("Loaded. Generating...")
out = generator("Write a short poem about moonlight:", max_new_tokens=40, temperature=0.7)
print(out[0]["generated_text"][:400])