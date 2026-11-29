"""Structured pruning of OPT MLP channels (physically removes rows/columns, so the model really shrinks)."""
import torch
import torch.nn as nn


@torch.no_grad()
def mlp_channel_scores(model, calib, device):
    """Wanda-sp style score for each MLP intermediate channel c of every layer:
    ||fc2.weight[:, c]||_2 * ||activation_c||_2, with activations collected on `calib`."""
    layers = model.model.decoder.layers
    energy = [torch.zeros(l.fc1.out_features, device=device) for l in layers]

    def make_hook(k):
        def hook(mod, inp, out):  # must return None, otherwise it replaces fc2's output
            a = inp[0].float()
            energy[k].add_(a.reshape(-1, a.shape[-1]).pow(2).sum(0))
        return hook

    hooks = [l.fc2.register_forward_hook(make_hook(k)) for k, l in enumerate(layers)]
    try:
        model.eval()
        for x in calib:
            model(x[None].to(device))
    finally:
        for h in hooks:
            h.remove()
    return [l.fc2.weight.norm(dim=0) * e.sqrt() for l, e in zip(layers, energy)]


@torch.no_grad()
def prune_mlp_channels(model, calib, keep_ratio, device):
    """Keep the top `keep_ratio` fraction of MLP channels in every decoder layer."""
    scores = mlp_channel_scores(model, calib, device)
    for layer, s in zip(model.model.decoder.layers, scores):
        keep = s.topk(int(keep_ratio * s.numel())).indices.sort().values
        fc1 = nn.Linear(layer.fc1.in_features, keep.numel(), device=device)
        fc1.weight.copy_(layer.fc1.weight[keep])
        fc1.bias.copy_(layer.fc1.bias[keep])
        fc2 = nn.Linear(keep.numel(), layer.fc2.out_features, device=device)
        fc2.weight.copy_(layer.fc2.weight[:, keep])
        fc2.bias.copy_(layer.fc2.bias)
        layer.fc1, layer.fc2 = fc1, fc2
    return model
