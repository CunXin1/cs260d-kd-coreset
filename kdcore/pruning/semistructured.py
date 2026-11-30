"""2:4 semi-structured pruning: in every group of 4 consecutive input weights, zero the 2 least important.

Importance is the Wanda score |W_ij| * ||X_j||_2 (Sun et al., 2024) with input-feature norms from calibration
data. NVIDIA Ampere and newer GPUs (including the RTX 4090) run 2:4 sparse matmuls on sparse tensor cores.
Pass `accelerate=True` to convert weights to PyTorch's semi-structured format for a real speed-up; otherwise
the zeros are stored densely. The sparsity is fixed at 50% of each pruned weight matrix.
"""
import torch
import torch.nn as nn

from .arch import block_linears, live_layers
from .calibration import run_calibration


@torch.no_grad()
def input_norms(model, calib, linears):
    sq = {}

    def make_hook(key):
        def hook(mod, inp, out):
            a = inp[0].float()
            e = a.reshape(-1, a.shape[-1]).pow(2).sum(0)
            sq[key] = sq[key] + e if key in sq else e
        return hook

    hooks = [m.register_forward_hook(make_hook(k)) for k, m in linears.items()]
    try:
        run_calibration(model, calib)
    finally:
        for h in hooks:
            h.remove()
    return {k: v.sqrt() for k, v in sq.items()}


def _to_semi_structured(lin):
    try:
        from torch.sparse import to_sparse_semi_structured
        lin.weight = nn.Parameter(to_sparse_semi_structured(lin.weight.data), requires_grad=False)
        return True
    except Exception:  # unsupported shape, dtype or platform: keep the dense, masked weight
        return False


@torch.no_grad()
def prune(model, calib, accelerate=False):
    linears = {(i, n): m for i, l in live_layers(model) for n, m in block_linears(l) if m.in_features % 4 == 0}
    norms = input_norms(model, calib, linears)
    converted = 0
    for key, lin in linears.items():
        if key not in norms:  # never ran on the calibration data (e.g. unused branch): leave it dense
            continue
        W = lin.weight.data
        score = (W.float().abs() * norms[key][None, :]).view(W.shape[0], -1, 4)
        top2 = score.topk(2, dim=-1).indices
        mask = torch.zeros_like(score, dtype=torch.bool).scatter_(-1, top2, True).view_as(W)
        W.mul_(mask)
        if accelerate:
            converted += _to_semi_structured(lin)
    return {"method": "2:4", "n_linears": len(linears), "n_pruned": len(norms), "n_accelerated": converted}
