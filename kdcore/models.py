"""The v2 model set. Kept free of heavy imports so scripts can read it cheaply."""

# Pruned, evaluated and recovered.
PRUNED_MODELS = [
    "Qwen/Qwen3-0.6B", "Qwen/Qwen3-8B",
    "meta-llama/Llama-3.2-3B-Instruct", "meta-llama/Llama-3.1-8B-Instruct",
    "google/gemma-4-E2B-it", "google/gemma-4-E4B-it",
    "mistralai/Ministral-3-3B-Instruct-2512-BF16", "mistralai/Ministral-3-8B-Instruct-2512-BF16",
]

# Evaluated only, never pruned or trained: NVIDIA's width- and depth-pruned + distilled Llama-3.1-8B, and their parent.
REFERENCE_MODELS = [
    "meta-llama/Llama-3.1-8B", "nvidia/Llama-3.1-Minitron-4B-Width-Base", "nvidia/Llama-3.1-Minitron-4B-Depth-Base",
]
