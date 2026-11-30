"""Save and re-apply pruning recipes.

A pruned model cannot be reloaded with from_pretrained (its layers have different shapes, or are pass-throughs),
so we store what pruning decided and re-apply it to the dense checkpoint:
    width  kept MLP channels per layer, and the compensation bias of down_proj
    depth  removed layer indices
    N:M    the bit-packed weight masks

    recipe_path(name, "width", 0.25)        # checkpoints/pruned/<model>/width_0.25.pt
    model, tok = load_model(name); apply_recipe(model, torch.load(path))
The full recipe (.pt, ~1 GB for a 2:4 8B model) stays local. results/pruning/ holds a JSON copy in git, complete
for depth, with the kept channels (bit-packed base64) but not the biases for width, and without the masks for N:M.
"""
import base64
from pathlib import Path

import numpy as np
import torch

from . import depth, semistructured, width

# The damage-map grid: (method, fraction of decoder-block parameters removed). Width and depth meet at 20% and 30%;
# width goes further (it degrades slowly), depth starts lower (it collapses early); 2:4 is fixed at 50%.
GRID = [("width", 0.2), ("width", 0.3), ("width", 0.4), ("depth", 0.1), ("depth", 0.2), ("depth", 0.3), ("2:4", None)]

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = ROOT / "checkpoints" / "pruned"


# Calibration of the main runs. Chat-format calibration keeps far more of an instruct model than plain C4 text
# (Qwen3-1.7B, width 20%: GSM8K kept 0.66 vs. 0.04); C4 runs are the ablation (results/*_c4/).
DEFAULT_CALIB = "chat"


def tag(method, target=None, calib=DEFAULT_CALIB):
    t = method.replace(":", "") + (f"_{target}" if target is not None else "")
    return t + (f"_calib-{calib}" if calib != DEFAULT_CALIB else "")


def recipe_path(name, method, target=None, calib=DEFAULT_CALIB):
    return CHECKPOINTS / name.replace("/", "__") / f"{tag(method, target, calib)}.pt"


def apply_recipe(model, recipe, accelerate=False):
    if recipe["model"] != model.config._name_or_path:
        raise ValueError(f"recipe is for {recipe['model']}, model is {model.config._name_or_path}")
    if recipe["method"] == "width":
        width.apply(model, recipe["kept_channels"], recipe.get("down_bias"))
    elif recipe["method"] == "depth":
        depth.apply(model, recipe["removed_layers"])
    else:
        semistructured.apply(model, recipe["masks"], accelerate)


def _channels_to_b64(keep, n):
    bits = np.zeros(n, dtype=bool)
    bits[keep.numpy()] = True
    return base64.b64encode(np.packbits(bits).tobytes()).decode()


def channels_from_b64(s, n):
    bits = np.unpackbits(np.frombuffer(base64.b64decode(s), dtype=np.uint8))[:n].astype(bool)
    return torch.from_numpy(np.flatnonzero(bits))


def to_json(recipe, mlp_width):
    """JSON-safe copy of a recipe; `mlp_width` is the dense MLP size per layer, needed to unpack kept channels."""
    out = {k: v for k, v in recipe.items() if k not in ("kept_channels", "masks", "down_bias")}
    if "kept_channels" in recipe:
        out["kept_channels"] = {str(i): {"n_dense": mlp_width[i], "n_kept": len(k), "bits": _channels_to_b64(k, mlp_width[i])}
                                for i, k in recipe["kept_channels"].items()}
    if "masks" in recipe:
        out["masked_linears"] = [f"{i}.{n}" for i, n in recipe["masks"]]
    return out
