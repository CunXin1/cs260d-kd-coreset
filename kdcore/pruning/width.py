"""Width pruning: remove MLP channels from every decoder layer (physically, so the model really shrinks).

Channel c is scored Wanda-sp style, ||W_down[:, c]||_2 * ||h_c||_2, where h = act(gate(x)) * up(x) is the input
to down_proj collected on calibration data. Each layer keeps the same fraction of its channels, rounded to a
multiple of `round_to` for efficient matmuls. Used by Minitron, FLAP and LLM-Pruner style width pruning.

Bias compensation (FLAP, An et al., 2024): a removed channel's input h_c is replaced by its calibration mean, so
down_proj gains a bias W_down[:, removed] @ mean(h_removed). This keeps the average MLP output unchanged and costs
nothing at inference.
"""
import torch
import torch.nn as nn

from .arch import live_layers, mlp_projections
from .calibration import run_calibration
from .stats import block_params


@torch.no_grad()
def channel_stats(model, calib):
    """Per layer: channel scores, and the mean of each channel's input to down_proj."""
    layers = live_layers(model)
    energy, total, count = {}, {}, {}

    def make_hook(i):
        def hook(mod, inp, out):  # must return None, otherwise it replaces down_proj's output
            a = inp[0].float().reshape(-1, inp[0].shape[-1])
            energy[i] = energy[i] + a.pow(2).sum(0) if i in energy else a.pow(2).sum(0)
            total[i] = total[i] + a.sum(0) if i in total else a.sum(0)
            count[i] = count.get(i, 0) + a.shape[0]
        return hook

    hooks = [mlp_projections(l)[2].register_forward_hook(make_hook(i)) for i, l in layers]
    try:
        run_calibration(model, calib)
    finally:
        for h in hooks:
            h.remove()
    scores = {i: mlp_projections(l)[2].weight.float().norm(dim=0) * energy[i].sqrt() for i, l in layers}
    means = {i: total[i] / count[i] for i, _ in layers}
    return scores, means


def mlp_params(model):
    return sum(p.numel() for _, l in live_layers(model) for m in mlp_projections(l) for p in m.parameters())


def keep_ratio_for_target(model, target):
    """Channel keep ratio that removes a `target` fraction of all decoder-block parameters."""
    r = 1 - target * block_params(model) / mlp_params(model)
    if r <= 0:
        raise ValueError(f"MLPs hold only {mlp_params(model) / block_params(model):.0%} of block parameters; "
                         f"cannot remove {target:.0%} by width pruning")
    return r


def _sliced(lin, keep, dim, bias=None):
    """Copy of nn.Linear `lin` keeping output rows (dim=0) or input columns (dim=1) `keep`; `bias` is added to
    the output bias (creating one if needed)."""
    w = lin.weight.index_select(dim, keep)
    has_bias = lin.bias is not None or bias is not None
    new = nn.Linear(w.shape[1], w.shape[0], bias=has_bias, device=w.device, dtype=w.dtype)
    new.weight.copy_(w)
    if has_bias:
        b = torch.zeros(w.shape[0], device=w.device, dtype=torch.float32)
        if lin.bias is not None:
            b += (lin.bias if dim == 1 else lin.bias[keep]).float()
        if bias is not None:
            b += bias.to(b.device).float()
        new.bias.copy_(b)
    return new


@torch.no_grad()
def apply(model, kept, down_bias=None):
    """Keep channels `kept[i]` (sorted index tensor) of layer i's MLP, adding `down_bias[i]` to down_proj if given.
    Used by prune() and to re-apply a saved recipe."""
    for i, layer in live_layers(model):
        keep = kept[i].to(layer.mlp.down_proj.weight.device)
        gate, up, down = mlp_projections(layer)
        layer.mlp.gate_proj, layer.mlp.up_proj = _sliced(gate, keep, 0), _sliced(up, keep, 0)
        layer.mlp.down_proj = _sliced(down, keep, 1, None if down_bias is None else down_bias[i])
        if hasattr(layer.mlp, "intermediate_size"):
            layer.mlp.intermediate_size = keep.numel()
    torch.cuda.empty_cache()


@torch.no_grad()
def prune(model, calib, keep_ratio=None, target=None, round_to=64, compensate=True):
    """Give either `keep_ratio` (fraction of channels kept per layer) or `target` (fraction of block params removed).
    `compensate` adds the FLAP bias for the removed channels."""
    if (keep_ratio is None) == (target is None):
        raise ValueError("pass exactly one of keep_ratio / target")
    if target is not None:
        keep_ratio = keep_ratio_for_target(model, target)
    scores, means = channel_stats(model, calib)
    kept, down_bias = {}, {} if compensate else None
    for i, layer in live_layers(model):
        s = scores[i]
        n_keep = max(round_to, int(round(keep_ratio * s.numel() / round_to)) * round_to)
        kept[i] = s.topk(min(n_keep, s.numel())).indices.sort().values.cpu()
        if compensate:
            removed = torch.ones(s.numel(), dtype=torch.bool, device=s.device)
            removed[kept[i].to(s.device)] = False
            W = mlp_projections(layer)[2].weight
            down_bias[i] = (W[:, removed].float() @ means[i][removed]).cpu()
    apply(model, kept, down_bias)
    return {"method": "width", "keep_ratio": keep_ratio, "target": target, "kept_channels": kept,
            "down_bias": down_bias}
