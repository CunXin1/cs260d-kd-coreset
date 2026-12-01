"""Training-free pruning variants for the exploration. All run layer by layer (SparseGPT style): each decoder layer
is pruned on the calibration activations that reach it through the already-pruned layers before it.

Width (MLP channels of every layer; the attention is untouched):
  select  wanda   ||W_down[:, c]|| * ||h_c|| (Wanda-sp, as kdcore/pruning/width.py)
          obs     structured Optimal Brain Surgeon on the down_proj input Gram matrix: greedily remove the channel
                  (block of channels) whose removal, after an optimal update of the remaining down_proj columns,
                  raises the layer's output error least (ZipLM / SlimGPT style). Includes the LS update below.
  recon   none    drop the channels
          bias    FLAP bias compensation (mean of the removed channels folded into a down_proj bias)
          ls      refit down_proj (+ bias) on the kept channels by ridge least squares, so the MLP output on the
                  calibration data matches the unpruned layer's output
Depth:
  replace none    pass-through (kdcore/pruning/depth.py)
          linear  each run of consecutive removed layers becomes y = x + A x + b, fitted by least squares on the
                  calibration hidden states (residual of the removed block); costs d^2 parameters per run.
"""
import torch
import torch.nn as nn

from kdcore.pruning import depth as depth_mod
from kdcore.pruning.arch import decoder_layers, is_skipped, live_layers, mlp_projections, model_device
from kdcore.pruning.width import _sliced, keep_ratio_for_target
from lib import log


class _Stop(Exception):
    pass


def _out(y):
    return y[0] if isinstance(y, tuple) else y


@torch.no_grad()
def layer0_inputs(model, calib, bs=8):
    """Hidden states entering decoder layer 0 for every calibration batch, plus the layer kwargs (position
    embeddings, causal mask), captured by a stand-in layer that stops the forward pass."""
    layers = decoder_layers(model)
    first = layers[0]
    hs, kw = [], {}

    class Catcher(nn.Module):
        def __init__(self):
            super().__init__()
            self.attention_type = getattr(first, "attention_type", "full_attention")

        def forward(self, hidden_states, *args, **kwargs):
            hs.append(hidden_states)
            kw.update(kwargs)
            raise _Stop

    layers[0] = Catcher()
    dev = model_device(model)
    try:
        for x in calib.split(bs):
            try:
                model(input_ids=x.to(dev), use_cache=False)
            except _Stop:
                pass
    finally:
        layers[0] = first
    kw.pop("past_key_values", None)
    kw["use_cache"] = False
    return hs, kw


def _ridge(G, damp):
    """G + damp * diag(G): scale-free damping (hidden states have a few massive dimensions)."""
    return G + damp * torch.diag(G.diagonal().clamp_min(1e-8))


def ls_recon(W, G, keep, damp):
    """down_proj weights on the kept channels plus a bias, minimizing the output error on the calibration data.
    W: (d_out, d_ff); G: (d_ff+1)^2 Gram of [h, 1]. Returns (W_new (d_out, k), bias (d_out))."""
    d_ff = W.shape[1]
    Ga = G.cpu().double()
    idx = torch.cat([keep.cpu(), torch.tensor([d_ff])])
    Wa = torch.cat([W.cpu().double(), torch.zeros(W.shape[0], 1, dtype=torch.float64)], 1)
    A = _ridge(Ga[idx][:, idx], damp)
    X = torch.linalg.solve(A, Ga[idx] @ Wa.T)  # (k+1, d_out)
    return X[:-1].T.float(), X[-1].float()


def flap_prior(W, G, keep):
    """(k+1, d_out) rows: the kept down_proj columns (transposed) and FLAP's bias for the removed channels."""
    d_ff = W.shape[1]
    Gc = G.cpu().double()
    mean = Gc[-1, :d_ff] / Gc[-1, -1]
    removed = torch.ones(d_ff, dtype=torch.bool)
    removed[keep.cpu()] = False
    Wc = W.cpu().double()
    return torch.cat([Wc[:, keep.cpu()].T, (Wc[:, removed] @ mean[removed])[None]], 0)


def ls_prior(G, C, keep, lam, X0):
    """Ridge LS shrunk toward a prior instead of toward zero:
    argmin_X ||[h_K, 1] X - T||^2 + lam * sum_j G_jj ||X_j - X0_j||^2  =  (G_KK + lam D)^-1 (C_K + lam D X0).
    With 32k correlated calibration tokens, plain LS overfits (held-out error above FLAP's); shrinking toward the
    FLAP-compensated weights with lam ~ 1 cuts held-out error 20-45% (explore/debug_ls.py)."""
    d_ff = G.shape[0] - 1
    idx = torch.cat([keep.cpu(), torch.tensor([d_ff])])
    Gk = G.cpu().double()[idx][:, idx]
    D = torch.diag(Gk.diagonal().clamp_min(1e-8))
    X = torch.linalg.solve(Gk + lam * D, C.cpu().double()[idx] + lam * D @ X0)  # (k+1, d_out)
    return X[:-1].T.float(), X[-1].float()


def ls_solve(G, C, keep, damp):
    """Ridge least squares of an arbitrary target T on [h_kept, 1]: G = [h,1]^T[h,1], C = [h,1]^T T."""
    d_ff = G.shape[0] - 1
    idx = torch.cat([keep.cpu(), torch.tensor([d_ff])])
    X = torch.linalg.solve(_ridge(G.cpu().double()[idx][:, idx], damp), C.cpu().double()[idx])  # (k+1, d_out)
    return X[:-1].T.float(), X[-1].float()


def obs_select(W, G, n_keep, damp, block=32):
    """Structured OBS: remove d_ff - n_keep channels in blocks, each time the ones with the smallest error
    ||W[:, c]||^2 / Hinv[c, c], updating the remaining columns and the inverse Hessian exactly for the block."""
    d_ff = W.shape[1]
    dev = W.device
    H = _ridge(G.cpu().double(), damp)
    Hinv = torch.linalg.inv(H).float().to(dev)
    Wa = torch.cat([W.float(), torch.zeros(W.shape[0], 1, device=dev)], 1)
    alive = torch.ones(d_ff + 1, dtype=torch.bool, device=dev)
    to_remove = d_ff - n_keep
    while to_remove > 0:
        m = min(block, to_remove)
        cand = alive.clone()
        cand[d_ff] = False  # the bias column is never removed
        d = Hinv.diagonal().clamp_min(1e-12)
        sal = torch.where(cand, Wa.pow(2).sum(0) / d, torch.full_like(d, float("inf")))
        S = sal.topk(m, largest=False).indices
        Hss_inv = torch.linalg.inv(Hinv[S][:, S].cpu().double()).float().to(dev)
        Wa -= Wa[:, S] @ Hss_inv @ Hinv[S, :]
        Hinv -= Hinv[:, S] @ Hss_inv @ Hinv[S, :]
        alive[S] = False
        Wa[:, S] = 0
        to_remove -= m
    keep = alive[:d_ff].nonzero().squeeze(1)
    return keep.cpu(), Wa[:, keep], Wa[:, d_ff]


def _set_down(layer, keep, W_new, bias):
    gate, up, down = mlp_projections(layer)
    keep_dev = keep.to(down.weight.device)
    layer.mlp.gate_proj, layer.mlp.up_proj = _sliced(gate, keep_dev, 0), _sliced(up, keep_dev, 0)
    new = nn.Linear(W_new.shape[1], W_new.shape[0], bias=bias is not None, device=down.weight.device,
                    dtype=down.weight.dtype)
    new.weight.copy_(W_new.to(new.weight.dtype))
    if bias is not None:
        new.bias.copy_(bias.to(new.bias.dtype))
    layer.mlp.down_proj = new
    if hasattr(layer.mlp, "intermediate_size"):
        layer.mlp.intermediate_size = keep.numel()


@torch.no_grad()
def width_sequential(model, calib, target=0.2, select="wanda", recon="lsp", damp=0.01, round_to=64,
                     keep_counts=None, bs=8, obs_block=32, lam=1.0):
    """Prune every layer's MLP to `keep_counts[i]` channels (default: the uniform count that removes `target`
    of the block parameters). Returns per-layer kept counts."""
    keep_ratio = keep_ratio_for_target(model, target) if keep_counts is None else None
    hs, kw = layer0_inputs(model, calib, bs)
    hs_dense = list(hs) if recon == "lsg" else None  # lsg: the unpruned model's hidden states, layer by layer
    counts = {}
    for i, layer in enumerate(decoder_layers(model)):
        if is_skipped(layer):
            continue
        d_ff = mlp_projections(layer)[2].in_features
        n_keep = keep_counts[i] if keep_counts is not None else \
            max(round_to, int(round(keep_ratio * d_ff / round_to)) * round_to)
        Y_dense = compress_mlp(layer, hs, hs_dense, kw, n_keep, select, recon, lam, damp, obs_block)
        counts[i] = n_keep
        hs = [_out(layer(x, **kw)) for x in hs]
        if hs_dense is not None:
            hs_dense = Y_dense
    return counts


@torch.no_grad()
def compress_mlp(layer, hs, hs_dense, kw, n_keep, select="wanda", recon="lsg", lam=1.0, damp=0.01, obs_block=32):
    """Keep n_keep MLP channels of `layer` (all of them is allowed: then lsg only corrects down_proj) and refit
    down_proj by `recon`. hs: hidden states entering the layer in the compressed model; hs_dense: the same in the
    unpruned model (needed for lsg). Returns the unpruned layer's outputs on hs_dense (lsg) or None."""
    down = mlp_projections(layer)[2]
    d_ff, d_out = down.in_features, down.out_features
    dev = down.weight.device
    G = torch.zeros(d_ff + 1, d_ff + 1, device=dev)
    C = torch.zeros(d_ff + 1, d_out, device=dev) if recon == "lsg" else None
    Y_dense = [_out(layer(x, **kw)) for x in hs_dense] if recon == "lsg" else None  # still the unpruned layer
    state = {}

    def pre_norm(mod, inp):  # residual stream entering the MLP sublayer
        state["r"] = inp[0]

    def hook(mod, inp):
        a = inp[0].reshape(-1, d_ff).float()
        a = torch.cat([a, torch.ones(a.shape[0], 1, device=a.device)], 1)
        G.add_(a.T @ a)
        if C is not None:  # target: the MLP output that would bring this layer back to the dense stream
            C.add_(a.T @ (Y_dense[state["b"]] - state["r"]).reshape(-1, d_out).float())

    hooks = [down.register_forward_pre_hook(hook)]
    if recon == "lsg":
        hooks.append(layer.post_attention_layernorm.register_forward_pre_hook(pre_norm))
    for b, x in enumerate(hs):
        state["b"] = b
        layer(x, **kw)
    for h in hooks:
        h.remove()
    W = down.weight.float()
    if select == "obs":
        keep, W_obs, b_obs = obs_select(W, G, n_keep, damp, obs_block)
    else:
        score = W.norm(dim=0) * G.diagonal()[:d_ff].clamp_min(0).sqrt()
        keep = score.topk(n_keep).indices.sort().values.cpu()
    if recon == "obs":  # OBS's own update (shrunk toward the original weights by its damping)
        W_new, bias = W_obs, b_obs
    elif recon == "ls":  # plain ridge LS (shrinks toward zero; overfits, kept for reference)
        W_new, bias = ls_recon(W, G, keep, damp)
    elif recon in ("lsp", "lsg"):
        if recon == "lsp":  # local target: this layer's unpruned MLP output on the same inputs
            Wa = torch.cat([W, torch.zeros(W.shape[0], 1, device=dev)], 1)
            C = G @ Wa.T
        W_new, bias = ls_prior(G, C, keep, lam, flap_prior(W, G, keep))
    else:
        W_new = W[:, keep.to(dev)]
        bias = None
        if recon == "bias":
            mean = G[-1, :d_ff] / G[-1, -1]
            removed = torch.ones(d_ff, dtype=torch.bool, device=dev)
            removed[keep.to(dev)] = False
            bias = W[:, removed] @ mean[removed]
    _set_down(layer, keep, W_new.to(dev), None if bias is None else bias.to(dev))
    del G, C
    return Y_dense


@torch.no_grad()
def compress_sequential(model, calib, removed=(), keep_counts=None, replace="linear", select="wanda", recon="lsg",
                        lam=1.0, damp=0.01, rdamp=1.0, bs=8, obs_block=32):
    """One layer-by-layer pass over the dense model, keeping both the compressed and the unpruned hidden states:
    removed layers -> a linear replacement fitted on the compressed stream (local target: the removed run applied
    to the same input; ridge `rdamp` toward the identity) or a pass-through; every other layer -> its MLP keeps
    keep_counts[i] channels (default: all) and down_proj is refit toward the unpruned stream (lsg). With all
    channels kept this only corrects the errors that the removed layers leave behind."""
    layers = decoder_layers(model)
    hs, kw = layer0_inputs(model, calib, bs)
    hs_dense = list(hs)
    starts = {r[0]: r for r in _runs(removed)}
    dev = model_device(model)
    i = 0
    while i < len(layers):
        if i in starts:
            run = starts[i]
            new_dense = []
            for x in hs_dense:
                for j in run:
                    x = _out(layers[j](x, **kw))
                new_dense.append(x)
            attn_type = getattr(layers[i], "attention_type", None)
            dtype = layers[i].mlp.down_proj.weight.dtype
            if replace == "linear":
                d = hs[0].shape[-1]
                G = torch.zeros(d + 1, d + 1, device=dev)
                C = torch.zeros(d + 1, d, device=dev)
                for x in hs:
                    y = x
                    for j in run:
                        y = _out(layers[j](y, **kw))
                    x1 = torch.cat([x.reshape(-1, d).float(), torch.ones(x.numel() // d, 1, device=dev)], 1)
                    G.add_(x1.T @ x1)
                    C.add_(x1.T @ (y - x).reshape(-1, d).float())
                sol = torch.linalg.solve(_ridge(G.cpu().double(), rdamp), C.cpu().double()).float()
                blk = LinearBlock(sol[:-1].T.contiguous().to(dev, dtype), sol[-1].to(dev, dtype), i, attn_type)
                del G, C
            for j in run:
                layers[j] = depth_mod.SkippedLayer(j, getattr(layers[j], "attention_type", None))
            if replace == "linear":
                layers[i] = blk
                hs = [_out(blk(x)) for x in hs]
            hs_dense = new_dense
            i = run[-1] + 1
            continue
        layer = layers[i]
        d_ff = mlp_projections(layer)[2].in_features
        n_keep = keep_counts.get(i, d_ff) if keep_counts else d_ff
        hs_dense = compress_mlp(layer, hs, hs_dense, kw, n_keep, select, recon, lam, damp, obs_block)
        hs = [_out(layer(x, **kw)) for x in hs]
        i += 1


def hybrid_keep(model, removed, target, n_repl_runs=0, round_to=64):
    """Uniform MLP channel count for the layers left after removing `removed`, so that layers + channels together
    remove `target` of the dense block parameters (linear replacements included)."""
    layers = decoder_layers(model)
    total = sum(p.numel() for l in layers for p in l.parameters())
    per_layer = sum(p.numel() for p in layers[0].parameters())
    d = layers[0].mlp.down_proj.out_features
    d_ff = layers[0].mlp.down_proj.in_features
    live = [i for i in range(len(layers)) if i not in set(removed)]
    need = target * total - len(removed) * per_layer + n_repl_runs * (d * d + d)
    per_channel = 3 * d  # gate row + up row + down column
    cut = max(0, int(round(need / len(live) / per_channel / round_to)) * round_to)
    return {i: d_ff - cut for i in live}


class LinearBlock(nn.Module):
    """Stands in for a run of removed decoder layers: y = x + A x + b. Marked skipped so width pruning and LoRA
    leave it alone; its parameters are counted by param_count()."""
    skipped = True
    replacement = True

    def __init__(self, A, b, layer_idx, attention_type=None):
        super().__init__()
        self.layer_idx = layer_idx
        if attention_type is not None:
            self.attention_type = attention_type
        self.proj = nn.Linear(A.shape[1], A.shape[0], bias=True, device=A.device, dtype=A.dtype)
        with torch.no_grad():
            self.proj.weight.copy_(A)
            self.proj.bias.copy_(b)

    def forward(self, hidden_states, *args, **kwargs):
        # cast: the replacement is trained in fp32 by recover.py --train_repl while the stream stays bf16
        return hidden_states + self.proj(hidden_states.to(self.proj.weight.dtype)).to(hidden_states.dtype)


def _runs(idx):
    runs, cur = [], []
    for i in sorted(idx):
        if cur and i == cur[-1] + 1:
            cur.append(i)
        else:
            if cur:
                runs.append(cur)
            cur = [i]
    if cur:
        runs.append(cur)
    return runs


@torch.no_grad()
def depth_replace(model, calib, removed, replace="linear", damp=0.01, bs=8, target="local"):
    """Remove layers `removed`; with replace="linear", each run of consecutive removed layers is replaced by a
    least-squares linear map fitted on the hidden states entering the run (through the pruned layers before it)."""
    if replace == "none":
        depth_mod.apply(model, removed)
        return {}
    layers = decoder_layers(model)
    hs, kw = layer0_inputs(model, calib, bs)
    hs_dense = list(hs) if target == "global" else None  # the unpruned model's stream, for global targets
    starts = {r[0]: r for r in _runs(removed)}
    dev = model_device(model)
    fits, i = {}, 0
    while i < len(layers):
        if i in starts:
            run = starts[i]
            d = hs[0].shape[-1]
            G = torch.zeros(d + 1, d + 1, device=dev)
            C = torch.zeros(d + 1, d, device=dev)
            new_hs, new_dense = [], []
            for b, x in enumerate(hs):
                y = hs_dense[b] if hs_dense is not None else x  # global: map the pruned stream to the dense one
                for j in run:
                    y = _out(layers[j](y, **kw))
                x1 = torch.cat([x.reshape(-1, d).float(), torch.ones(x.numel() // d, 1, device=dev)], 1)
                G.add_(x1.T @ x1)
                C.add_(x1.T @ (y - x).reshape(-1, d).float())
                new_hs.append(x)
                new_dense.append(y)
            sol = torch.linalg.solve(_ridge(G.cpu().double(), damp), C.cpu().double()).float()  # (d+1, d)
            A, b = sol[:-1].T.contiguous(), sol[-1]
            dtype = layers[i].mlp.down_proj.weight.dtype
            blk = LinearBlock(A.to(dev, dtype), b.to(dev, dtype), i, getattr(layers[i], "attention_type", None))
            for j in run:
                layers[j] = depth_mod.SkippedLayer(j, getattr(layers[j], "attention_type", None))
            layers[i] = blk
            hs = [_out(blk(x)) for x in new_hs]
            if hs_dense is not None:
                hs_dense = new_dense
            fits[i] = {"run": run}
            del G, C
            i = run[-1] + 1
        else:
            if not is_skipped(layers[i]):
                hs = [_out(layers[i](x, **kw)) for x in hs]
                if hs_dense is not None:
                    hs_dense = [_out(layers[i](x, **kw)) for x in hs_dense]
            i += 1
    return fits


def param_count(model):
    """Decoder-block parameters, including linear replacements of removed layers."""
    live = sum(p.numel() for _, l in live_layers(model) for p in l.parameters())
    repl = sum(p.numel() for l in decoder_layers(model) if getattr(l, "replacement", False) for p in l.parameters())
    return live + repl
