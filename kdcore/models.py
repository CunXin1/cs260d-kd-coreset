"""The v2 model set. Kept free of heavy imports so scripts can read it cheaply."""

# Pruned, evaluated and recovered: three families, a small and a large model each.
PRUNED_MODELS = [
    "Qwen/Qwen3-1.7B", "Qwen/Qwen3-8B",
    "google/gemma-4-E2B-it", "google/gemma-4-E4B-it",
    "mistralai/Ministral-3-3B-Instruct-2512-BF16", "mistralai/Ministral-3-8B-Instruct-2512-BF16",
]

# Evaluated only, never pruned or trained. Two industrial prune-and-distill references, each with its parent:
# - NVIDIA's Minitron-4B Width / Depth, pruned from Llama-3.1-8B (base);
# - Mistral Small 3.1 (24B), the parent from which Ministral 3 3B / 8B were pruned and distilled ("cascade
#   distillation"). It does not fit on a 24GB GPU in bf16, so on the 4090 it is evaluated in 4-bit (QUANTIZED_4BIT).
REFERENCE_MODELS = [
    "meta-llama/Llama-3.1-8B", "nvidia/Llama-3.1-Minitron-4B-Width-Base", "nvidia/Llama-3.1-Minitron-4B-Depth-Base",
    "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
]
QUANTIZED_4BIT = ["mistralai/Mistral-Small-3.1-24B-Instruct-2503"]

# Dropped on 2026-11-29; their dense and partial pruning results stay in results/ as a record.
# Qwen3-0.6B collapses at 15% width pruning (chance-level scores), so it says little about recovery.
DROPPED_MODELS = [
    "Qwen/Qwen3-0.6B", "meta-llama/Llama-3.2-3B-Instruct", "meta-llama/Llama-3.1-8B-Instruct",
]
