import os
import sys
import traceback
print("Python:", sys.version)
print("Torch info will follow...")

try:
    import torch
    print("torch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
except Exception:
    print("Failed importing torch")
    traceback.print_exc()

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    print("transformers imported")
except Exception:
    print("Failed importing transformers")
    traceback.print_exc()

MODEL = os.environ.get("MODEL_NAME", "distilgpt2")

print("STEP 1: Loading tokenizer...")
try:
    tok = AutoTokenizer.from_pretrained(MODEL, use_fast=False)
    print("Tokenizer loaded OK")
except Exception:
    print("Tokenizer load FAILED")
    traceback.print_exc()
    sys.exit(1)

print("STEP 2: Loading model (AutoModelForCausalLM.from_pretrained)...")
try:
    model = AutoModelForCausalLM.from_pretrained(MODEL)
    print("Model loaded OK")
except Exception:
    print("Model load FAILED")
    traceback.print_exc()
    sys.exit(1)

print("STEP 3: Tokenize a prompt...")
try:
    inputs = tok("Write a short poem about moonlight:", return_tensors="pt")
    print("Tokenization OK, input ids length:", inputs["input_ids"].shape)
except Exception:
    print("Tokenization FAILED")
    traceback.print_exc()
    sys.exit(1)

print("STEP 4: Generate with model.generate (single forward)")
try:
    out = model.generate(**inputs, max_new_tokens=20)
    print("Generation OK, output shape:", out.shape)
    print("Sample:", out[0][:50])
except Exception:
    print("Generation FAILED")
    traceback.print_exc()
    sys.exit(1)

print("ALL STEPS OK")