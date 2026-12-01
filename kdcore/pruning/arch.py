"""Model adapters: load any of the v2 models and locate the parts that pruning touches.

Covers Qwen3, Llama-3, Gemma 4 and Ministral 3 (and OPT-style models have their own kdcore/prune.py).
For multimodal checkpoints (Gemma 4, Ministral 3) only the language model is returned; the vision and
audio towers are left untouched.
"""
import os

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig


def load_model(name, dtype=torch.bfloat16, device="cuda", load_4bit=False):
    """`load_4bit` loads NF4 weights (bitsandbytes) for references too large for the GPU in bf16. Never prune these."""
    # Ministral 3 ships a tokenizer regex that mis-tokenizes some text unless this flag is set
    tok_kw = {"fix_mistral_regex": True} if "mistral" in name.lower() else {}
    tok = AutoTokenizer.from_pretrained(name, **tok_kw)
    budget = os.environ.get("KD_GPU_GB")  # share the GPU: PyTorch raises out-of-memory above this instead of
    if budget and device == "cuda":       # spilling into shared system memory (Windows), which is 10x slower
        torch.cuda.set_per_process_memory_fraction(min(1.0, float(budget) * 1e9 / torch.cuda.mem_get_info()[1]))
    kw = {"dtype": dtype, "device_map": device}
    if load_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=dtype)
    try:
        model = AutoModelForCausalLM.from_pretrained(name, **kw)
    except ValueError:  # Ministral 3 / Mistral Small 3.1 only register an image-text-to-text class
        model = AutoModelForImageTextToText.from_pretrained(name, **kw)
    model.eval()
    return model, tok


def language_model(model):
    """The decoder stack: Qwen/Llama have model.model; Gemma 4 / Ministral 3 nest it as model.model.language_model."""
    inner = getattr(model, "model", model)
    return getattr(inner, "language_model", inner)


def decoder_layers(model):
    return language_model(model).layers


def is_skipped(layer):
    return getattr(layer, "skipped", False)


def live_layers(model):
    """(index, layer) for decoder layers that depth pruning has not removed."""
    return [(i, l) for i, l in enumerate(decoder_layers(model)) if not is_skipped(l)]


def mlp_projections(layer):
    """(gate_proj, up_proj, down_proj) of a gated MLP (SwiGLU / GeGLU): down(act(gate(x)) * up(x))."""
    mlp = layer.mlp
    return mlp.gate_proj, mlp.up_proj, mlp.down_proj


def block_linears(layer):
    """All nn.Linear modules inside one decoder layer, with their names (attention, MLP, Gemma per-layer gates)."""
    return [(n, m) for n, m in layer.named_modules() if isinstance(m, nn.Linear)]


def model_device(model):
    return next(model.parameters()).device
