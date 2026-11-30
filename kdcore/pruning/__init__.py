"""Structured pruning for the v2 models (Qwen3, Llama-3, Gemma 4, Ministral 3).

Three methods, from coarse to fine granularity:
    depth  remove whole decoder layers              (depth.py)
    width  remove MLP channels in every layer       (width.py)
    N:M    keep N of every M consecutive weights    (semistructured.py): "2:4" removes 50%, "3:4" removes 25%

    model, tok = load_model("Qwen/Qwen3-0.6B")
    calib = load_calibration(tok, "c4", n=64)
    info = prune(model, "width", calib, target=0.25)   # remove 25% of decoder-block parameters
"""
from ..models import PRUNED_MODELS, REFERENCE_MODELS
from . import depth, semistructured, width
from .arch import decoder_layers, language_model, live_layers, load_model
from .calibration import bos_first, load_calibration
from .stats import block_params, latency, summary

METHODS = {"width": width.prune, "depth": depth.prune}


def prune(model, method, calib, **kwargs):
    """`method` is "width", "depth" (both take target=...) or an N:M pattern such as "2:4" or "3:4"."""
    name = model.config._name_or_path
    if name not in PRUNED_MODELS:
        why = "is a reference model (evaluation only)" if name in REFERENCE_MODELS else "is not in PRUNED_MODELS"
        raise ValueError(f"{name} {why}; see kdcore/models.py")
    if ":" in method:
        n, m = map(int, method.split(":"))
        return semistructured.prune(model, calib, n=n, m=m, **kwargs)
    return METHODS[method](model, calib, **kwargs)
