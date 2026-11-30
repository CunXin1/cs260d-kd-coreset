"""Download the v2 model set (proposal2.md) into the HuggingFace cache.

Llama repos are gated: accept the license on huggingface.co and run `huggingface-cli login` first.
"""
import argparse

from huggingface_hub import snapshot_download

MODELS = [
    "Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B",
    "meta-llama/Llama-3.2-1B-Instruct", "meta-llama/Llama-3.2-3B-Instruct", "meta-llama/Llama-3.1-8B-Instruct",
    "google/gemma-4-E2B-it", "google/gemma-4-E4B-it",
    "mistralai/Ministral-3-3B-Instruct-2512-BF16", "mistralai/Ministral-3-8B-Instruct-2512-BF16",
]
# skip duplicate weight formats: Meta's original/ checkpoints and Mistral's consolidated.safetensors
IGNORE = ["original/*", "consolidated.safetensors", "*.pth", "*.gguf"]

p = argparse.ArgumentParser()
p.add_argument("models", nargs="*", default=MODELS)
args = p.parse_args()

failed = []
for m in args.models:
    print(f"== {m}", flush=True)
    try:
        path = snapshot_download(m, ignore_patterns=IGNORE)
        print(f"   ok -> {path}", flush=True)
    except Exception as e:
        print(f"   FAILED: {type(e).__name__}: {e}".splitlines()[0], flush=True)
        failed.append(m)
print("done" if not failed else f"done, failed: {failed}")
