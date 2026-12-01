"""Why does LS refit of down_proj hurt? Per layer (dense model, no upstream pruning): relative output error of the
pruned MLP on fit chunks and 16 held-out chunks, for bias compensation vs. ridge LS shrunk toward the bias-compensated
weights (prior) at several strengths, with 48 or 112 fit chunks. Errors are also reported without the 0.1% tokens of
largest output norm (massive activations)."""
import torch

from lib import calib_from_pool, chat_pool, load, log  # noqa: I001  (lib first: it puts the repo on sys.path)
from kdcore.pruning.arch import decoder_layers, mlp_projections
from kdcore.pruning.width import keep_ratio_for_target

model, tok = load()
calib = calib_from_pool(chat_pool(), n=128)
dev = next(model.parameters()).device
r = keep_ratio_for_target(model, 0.2)
for li in (1, 14, 22, 27):
    layer = decoder_layers(model)[li]
    down = mlp_projections(layer)[2]
    H = []
    h = down.register_forward_pre_hook(lambda m, inp: H.append(inp[0].reshape(-1, inp[0].shape[-1]).cpu()))
    with torch.no_grad():
        for x in calib.split(8):
            model(input_ids=x.to(dev), use_cache=False)
    h.remove()
    Hall = torch.cat(H).float()
    Ht = Hall[112 * 512:]
    W = down.weight.float().cpu()
    Yt = Ht @ W.T
    tnorm = Yt.norm(dim=1)
    typical = tnorm <= tnorm.quantile(0.999)
    d_ff = W.shape[1]
    n_keep = int(round(r * d_ff / 64)) * 64

    def err(Wk, b, Hk, Y, mask=None):
        E = (Hk @ Wk.T + b - Y).pow(2).sum(1)
        S = Y.pow(2).sum(1)
        return (E.sum() / S.sum()).item() if mask is None else (E[mask].sum() / S[mask].sum()).item()

    log(f"layer {li}:")
    for n_fit_chunks in (48, 112):
        Hf = Hall[:n_fit_chunks * 512]
        Yf = Hf @ W.T
        keep = (W.norm(dim=0) * Hf.pow(2).sum(0).sqrt()).topk(n_keep).indices.sort().values
        rem = torch.ones(d_ff, dtype=torch.bool)
        rem[keep] = False
        b0 = W[:, rem] @ Hf[:, rem].mean(0)
        X0 = torch.cat([W[:, keep].T, b0[None]], 0).double()  # prior: bias-compensated weights
        A = torch.cat([Hf[:, keep], torch.ones(len(Hf), 1)], 1).double()
        G, C = A.T @ A, A.T @ Yf.double()
        D = torch.diag(G.diagonal())
        rows = [("bias", W[:, keep], b0)]
        for lam in (0.01, 0.1, 1.0, 10.0):
            X = torch.linalg.solve(G + lam * D, C + lam * D @ X0).float()
            rows.append((f"prior l={lam:g}", X[:-1].T, X[-1]))
        for name, Wk, b in rows:
            log(f"  fit {n_fit_chunks:3d} {name:12s} fit {err(Wk, b, Hf[:, keep], Yf):.4f}  test {err(Wk, b, Ht[:, keep], Yt):.4f}"
                f"  test typical {err(Wk, b, Ht[:, keep], Yt, typical):.4f}")
    del H, Hall, Ht
