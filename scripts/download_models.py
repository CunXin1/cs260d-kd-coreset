"""Download the v2 model set (proposal2.md) into the HuggingFace cache.

Llama repos are gated: accept the license on huggingface.co and run `huggingface-cli login` first.
"""
import argparse
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kdcore.models import PRUNED_MODELS, REFERENCE_MODELS  # noqa: E402

MODELS = PRUNED_MODELS + REFERENCE_MODELS
# skip duplicate weight formats: Meta's original/ checkpoints, Mistral's consolidated.safetensors, NeMo checkpoints
IGNORE = ["original/*", "consolidated.safetensors", "*.pth", "*.gguf", "nemo/*", "*.nemo"]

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
