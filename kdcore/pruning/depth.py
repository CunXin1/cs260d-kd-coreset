"""Depth pruning: remove whole decoder layers (ShortGPT-style Block Influence, as in Minitron-Depth).

Layer i is scored by its Block Influence BI_i = 1 - E_tokens[cos(x_in, x_out)] on calibration data; the layers
that change the hidden state least are removed in one shot.

Removed layers are replaced by a pass-through module instead of being deleted from the list. Their weights are
freed and their compute is skipped, but layer indices stay valid. This matters for Gemma 4, whose per-layer
embeddings, layer_types and KV-sharing are all indexed by layer position.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .arch import decoder_layers, live_layers
from .calibration import run_calibration
from .stats import block_params


class SkippedLayer(nn.Module):
    """Stands in for a removed decoder layer: returns its input hidden states unchanged."""
    skipped = True

    def __init__(self, layer_idx, attention_type=None):
        super().__init__()
        self.layer_idx = layer_idx
        if attention_type is not None:
            self.attention_type = attention_type

    def forward(self, hidden_states, *args, **kwargs):
        return hidden_states


@torch.no_grad()
def block_influence(model, calib):
    layers = live_layers(model)
    total, count = {}, {}

    def make_hook(i):
        def hook(mod, args, kwargs, out):
            x = args[0] if args else kwargs["hidden_states"]
            y = out[0] if isinstance(out, tuple) else out
            cos = F.cosine_similarity(x.float(), y.float(), dim=-1)
            total[i] = total.get(i, 0.0) + cos.sum().item()
            count[i] = count.get(i, 0) + cos.numel()
        return hook

    hooks = [l.register_forward_hook(make_hook(i), with_kwargs=True) for i, l in layers]
    try:
        run_calibration(model, calib)
    finally:
        for h in hooks:
            h.remove()
    return {i: 1 - total[i] / count[i] for i, _ in layers}


def removable(model):
    """Indices that may be removed. Keep the first and last layer, as ShortGPT does. The KV cache also reads
    the sequence length from layer 0. For Gemma 4, keep the layers whose K/V later layers reuse."""
    layers = decoder_layers(model)
    keep = {0, len(layers) - 1}
    keep |= {i for i, l in enumerate(layers) if getattr(getattr(l, "self_attn", None), "store_full_length_kv", False)}
    return [i for i, l in live_layers(model) if i not in keep]


def _n_params(module):
    return sum(p.numel() for p in module.parameters())


def apply(model, removed):
    """Replace layers `removed` by pass-throughs. Used by prune() and to re-apply a saved recipe."""
    layers = decoder_layers(model)
    for i in removed:
        layers[i] = SkippedLayer(i, getattr(layers[i], "attention_type", None))
    torch.cuda.empty_cache()


@torch.no_grad()
def prune(model, calib, n_layers=None, target=None):
    """Give either `n_layers` (number of layers to remove) or `target` (fraction of block params removed)."""
    if (n_layers is None) == (target is None):
        raise ValueError("pass exactly one of n_layers / target")
    scores = block_influence(model, calib)
    layers = decoder_layers(model)
    order = sorted(removable(model), key=lambda i: scores[i])
    if target is not None:
        goal, removed, chosen = target * block_params(model), 0, []
        for i in order:
            if removed >= goal:
                break
            chosen.append(i)
            removed += _n_params(layers[i])
    else:
        chosen = order[:n_layers]
    if not chosen or (n_layers is not None and len(chosen) < n_layers):
        raise ValueError(f"only {len(order)} removable layers")
    apply(model, chosen)
    return {"method": "depth", "target": target, "removed_layers": sorted(chosen),
            "block_influence": {i: round(s, 5) for i, s in scores.items()}}
