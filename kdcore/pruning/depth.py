"""Depth pruning: remove whole decoder layers.

Two ways to choose the layers:
    loss  (default) greedy and iterative, as the PPL criterion of Shortened LLaMA (Kim et al., 2024): at each step,
          try skipping every remaining candidate and remove the one whose absence raises the calibration loss
          least; repeat until the target is reached. It sees the actual effect on the output, so it also avoids
          layers that other layers depend on (Gemma 4's KV-sharing tail).
    bi    one shot, by Block Influence BI_i = 1 - E_tokens[cos(x_in, x_out)] (ShortGPT, Minitron-Depth). It
          ignores interactions between removed layers and collapses Gemma 4 at 25% removal.

Removed layers are replaced by a pass-through module instead of being deleted from the list. Their weights are
freed and their compute is skipped, but layer indices stay valid. This matters for Gemma 4, whose per-layer
embeddings, layer_types and KV-sharing are all indexed by layer position.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .arch import decoder_layers, live_layers, model_device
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


@torch.no_grad()
def calibration_loss(model, calib, batch=2):
    """Mean next-token cross-entropy on the calibration chunks."""
    device = model_device(model)
    total, n = 0.0, 0
    for x in calib.split(batch):
        x = x.to(device)
        logits = model(input_ids=x, use_cache=False).logits
        total += F.cross_entropy(logits[:, :-1].flatten(0, 1).float(), x[:, 1:].flatten(), reduction="sum").item()
        n += x[:, 1:].numel()
        del logits
    return total / n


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


def _skip_loss(model, i, calib):
    """Calibration loss with layer i skipped; the layer is put back afterwards."""
    layers = decoder_layers(model)
    original = layers[i]
    layers[i] = SkippedLayer(i, getattr(original, "attention_type", None))
    try:
        return calibration_loss(model, calib)
    finally:
        layers[i] = original


@torch.no_grad()
def prune(model, calib, n_layers=None, target=None, criterion="loss", n_score=16):
    """Give either `n_layers` (number of layers to remove) or `target` (fraction of block params removed).
    `criterion` is "loss" (iterative, scored on the first `n_score` calibration chunks) or "bi" (one shot)."""
    if (n_layers is None) == (target is None):
        raise ValueError("pass exactly one of n_layers / target")
    layers = decoder_layers(model)
    goal = target * block_params(model) if target is not None else None

    def done(chosen, removed):
        return removed >= goal if goal is not None else len(chosen) >= n_layers

    chosen, removed, info = [], 0, {}
    if criterion == "bi":
        scores = block_influence(model, calib)
        for i in sorted(removable(model), key=lambda i: scores[i]):
            if done(chosen, removed):
                break
            chosen.append(i)
            removed += _n_params(layers[i])
        info["block_influence"] = {i: round(s, 5) for i, s in scores.items()}
        apply(model, chosen)
    else:
        sub = calib[:n_score]
        trace = [round(calibration_loss(model, sub), 4)]
        while not done(chosen, removed):
            candidates = removable(model)
            if not candidates:
                break
            losses = {i: _skip_loss(model, i, sub) for i in candidates}
            best = min(losses, key=losses.get)
            removed += _n_params(layers[best])
            apply(model, [best])
            chosen.append(best)
            trace.append(round(losses[best], 4))
        info["loss_trace"] = trace  # calibration loss before any removal, then after each removal
    if not chosen or (n_layers is not None and len(chosen) < n_layers):
        raise ValueError(f"only {len(chosen)} removable layers")
    return {"method": "depth", "criterion": criterion, "target": target, "removed_layers": sorted(chosen),
            "removal_order": chosen, **info}
