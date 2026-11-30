"""Width pruning: remove MLP channels from every decoder layer (physically, so the model really shrinks).

Channel c is scored Wanda-sp style, ||W_down[:, c]||_2 * ||h_c||_2, where h = act(gate(x)) * up(x) is the input
to down_proj collected on calibration data. Each layer keeps the same fraction of its channels, rounded to a
multiple of `round_to` for efficient matmuls. Used by Minitron, FLAP and LLM-Pruner style width pruning.
"""
import torch
import torch.nn as nn

from .arch import live_layers, mlp_projections
from .calibration import run_calibration
from .stats import block_params


@torch.no_grad()
def channel_scores(model, calib):
    layers = live_layers(model)
    energy = {}

    def make_hook(i):
        def hook(mod, inp, out):  # must return None, otherwise it replaces down_proj's output
            a = inp[0].float()
            e = a.reshape(-1, a.shape[-1]).pow(2).sum(0)
            energy[i] = energy[i] + e if i in energy else e
        return hook

    hooks = [mlp_projections(l)[2].register_forward_hook(make_hook(i)) for i, l in layers]
    try:
        run_calibration(model, calib)
    finally:
        for h in hooks:
            h.remove()
    return {i: mlp_projections(l)[2].weight.float().norm(dim=0) * energy[i].sqrt() for i, l in layers}


def mlp_params(model):
    return sum(p.numel() for _, l in live_layers(model) for m in mlp_projections(l) for p in m.parameters())


def keep_ratio_for_target(model, target):
    """Channel keep ratio that removes a `target` fraction of all decoder-block parameters."""
    r = 1 - target * block_params(model) / mlp_params(model)
    if r <= 0:
        raise ValueError(f"MLPs hold only {mlp_params(model) / block_params(model):.0%} of block parameters; "
                         f"cannot remove {target:.0%} by width pruning")
    return r


def _sliced(lin, keep, dim):
    """Copy of nn.Linear `lin` keeping output rows (dim=0) or input columns (dim=1) `keep`."""
    w = lin.weight.index_select(dim, keep)
    new = nn.Linear(w.shape[1], w.shape[0], bias=lin.bias is not None, device=w.device, dtype=w.dtype)
    new.weight.copy_(w)
    if lin.bias is not None:
        new.bias.copy_(lin.bias if dim == 1 else lin.bias[keep])
    return new


@torch.no_grad()
def apply(model, kept):
    """Keep channels `kept[i]` (sorted index tensor) of layer i's MLP. Used by prune() and to re-apply a saved recipe."""
    for i, layer in live_layers(model):
        keep = kept[i].to(layer.mlp.down_proj.weight.device)
        gate, up, down = mlp_projections(layer)
        layer.mlp.gate_proj, layer.mlp.up_proj = _sliced(gate, keep, 0), _sliced(up, keep, 0)
        layer.mlp.down_proj = _sliced(down, keep, 1)
        if hasattr(layer.mlp, "intermediate_size"):
            layer.mlp.intermediate_size = keep.numel()
    torch.cuda.empty_cache()


@torch.no_grad()
def prune(model, calib, keep_ratio=None, target=None, round_to=64):
    """Give either `keep_ratio` (fraction of channels kept per layer) or `target` (fraction of block params removed)."""
    if (keep_ratio is None) == (target is None):
        raise ValueError("pass exactly one of keep_ratio / target")
    if target is not None:
        keep_ratio = keep_ratio_for_target(model, target)
    scores = channel_scores(model, calib)
    kept = {}
    for i, _ in live_layers(model):
        s = scores[i]
        n_keep = max(round_to, int(round(keep_ratio * s.numel() / round_to)) * round_to)
        kept[i] = s.topk(min(n_keep, s.numel())).indices.sort().values.cpu()
    apply(model, kept)
    return {"method": "width", "keep_ratio": keep_ratio, "target": target, "kept_channels": kept}
