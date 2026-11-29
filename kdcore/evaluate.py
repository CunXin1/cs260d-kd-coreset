import math

import torch
import torch.nn.functional as F


@torch.no_grad()
def perplexity(model, segments, device):
    """Token-level perplexity over (n, L) segments, each scored independently."""
    model.eval()
    nll, count = 0.0, 0
    for x in segments:
        x = x[None].to(device)
        logits = model(x).logits.float()
        nll += F.cross_entropy(logits[0, :-1], x[0, 1:], reduction="sum").item()
        count += x.shape[1] - 1
    return math.exp(nll / count)


def n_params(model):
    return sum(p.numel() for p in model.parameters())
