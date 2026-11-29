"""One-shot unstructured pruning baselines: SparseGPT (Frantar & Alistarh, 2023) and magnitude pruning.

SparseGPT is run sequentially, layer by layer, on OPT models. The calibration Hessian of each
linear layer is H = sum_j w_j X_j X_j^T, with optional per-sample weights w_j (uniform by default),
so a weighted calibration coreset can be plugged in directly.
"""
import math

import torch
import torch.nn as nn


class SparseGPTLayer:
    def __init__(self, layer, device):
        self.layer = layer
        cols = layer.weight.shape[1]
        self.H = torch.zeros(cols, cols, device=device)
        self.wsum = 0.0
        self.cur_w = 1.0  # weight of the calibration sample currently flowing through

    def add_batch(self, inp):
        x = inp.reshape(-1, inp.shape[-1]).float()  # (tokens, cols)
        w = self.cur_w * x.shape[0]
        self.H *= self.wsum / (self.wsum + w)
        self.wsum += w
        x = math.sqrt(2 * self.cur_w / self.wsum) * x
        self.H += x.T @ x

    @torch.no_grad()
    def prune(self, sparsity, blocksize=128, percdamp=0.01):
        W = self.layer.weight.data.clone().float().cpu()
        H = self.H.cpu()
        del self.H
        rows, cols = W.shape
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0
        H += percdamp * torch.mean(torch.diag(H)) * torch.eye(cols)
        Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
        for i1 in range(0, cols, blocksize):
            i2 = min(i1 + blocksize, cols)
            W1 = W[:, i1:i2].clone()
            Q1, Err1 = torch.zeros_like(W1), torch.zeros_like(W1)
            Hinv1 = Hinv[i1:i2, i1:i2]
            tmp = W1 ** 2 / torch.diag(Hinv1).reshape(1, -1) ** 2
            thresh = torch.sort(tmp.flatten())[0][int(tmp.numel() * sparsity)]
            mask1 = tmp <= thresh
            for i in range(i2 - i1):
                w, d = W1[:, i], Hinv1[i, i]
                q = w.clone()
                q[mask1[:, i]] = 0
                Q1[:, i] = q
                err = (w - q) / d
                W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
                Err1[:, i] = err
            W[:, i1:i2] = Q1
            W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
        self.layer.weight.data = W.to(self.layer.weight.device, self.layer.weight.dtype)


@torch.no_grad()
def sparsegpt_prune(model, samples, sparsity, device, weights=None):
    """samples: list of (1, L) token tensors; weights: optional per-sample calibration weights."""
    weights = weights if weights is not None else [1.0] * len(samples)
    layers = model.model.decoder.layers
    model.to(device)
    cache = {"inps": [], "kw": None}

    class Catcher(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, hs, *a, **kw):
            cache["inps"].append(hs)
            cache["kw"] = kw
            raise ValueError

    layers[0] = Catcher(layers[0])
    for s in samples:
        try:
            model(s.to(device))
        except ValueError:
            pass
    layers[0] = layers[0].m
    inps, kw = cache["inps"], cache["kw"]

    for layer in layers:
        subset = {n: m for n, m in layer.named_modules() if isinstance(m, nn.Linear)}
        gpts = {n: SparseGPTLayer(m, device) for n, m in subset.items()}

        def make_hook(name):
            def hook(mod, inp, out):  # returns None
                gpts[name].add_batch(inp[0].data)
            return hook

        hooks = [m.register_forward_hook(make_hook(n)) for n, m in subset.items()]
        for j, x in enumerate(inps):
            for g in gpts.values():
                g.cur_w = weights[j]
            layer(x, **kw)
        for h in hooks:
            h.remove()
        for g in gpts.values():
            g.prune(sparsity)
        outs = []
        for x in inps:
            o = layer(x, **kw)
            outs.append(o[0] if isinstance(o, tuple) else o)
        inps = outs
    return model


@torch.no_grad()
def magnitude_prune(model, sparsity):
    """Data-free baseline: zero the smallest-|w| fraction of every decoder linear layer."""
    for layer in model.model.decoder.layers:
        for mod in layer.modules():
            if isinstance(mod, nn.Linear):
                W = mod.weight.data
                thresh = W.abs().flatten().kthvalue(int(W.numel() * sparsity)).values
                W[W.abs() <= thresh] = 0
    return model
