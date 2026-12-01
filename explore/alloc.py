"""Non-uniform width allocation: measure how much each layer's MLP can lose, then spread the same total removal
unevenly (sensitive layers keep more channels).

Sensitivity of layer i: calibration-loss increase when only layer i loses its `probe` lowest-scoring channels
(Wanda-sp scores, channels masked to zero). Allocation: removal fraction p_i proportional to s_i^(-alpha), rescaled
so the total number of removed channels matches the uniform setting, clipped to [lo, hi], rounded to 64.

    python explore/alloc.py --target 0.2 --alphas 0.5 1.0
"""
import argparse
import json

import torch

from kdcore.pruning import width as width_mod
from kdcore.pruning.arch import live_layers, mlp_projections
from kdcore.pruning.depth import calibration_loss
from lib import OUT, calib_from_pool, chat_pool, load, log

p = argparse.ArgumentParser()
p.add_argument("--target", type=float, default=0.2)
p.add_argument("--probe", type=float, default=0.5, help="fraction of channels masked when probing a layer")
p.add_argument("--alphas", type=float, nargs="+", default=[0.5, 1.0])
p.add_argument("--lo", type=float, default=0.05)
p.add_argument("--hi", type=float, default=0.6)
p.add_argument("--n_score", type=int, default=16)
args = p.parse_args()

model, tok = load()
calib = calib_from_pool(chat_pool(), n=64)
sens_path = OUT / f"sensitivity_probe{args.probe}.json"
if sens_path.exists():
    sens = {int(k): v for k, v in json.loads(sens_path.read_text()).items()}
else:
    scores, _ = width_mod.channel_stats(model, calib)
    sub = calib[:args.n_score]
    base = calibration_loss(model, sub)
    sens = {}
    for i, layer in live_layers(model):
        s = scores[i]
        mask = torch.ones_like(s)
        mask[s.topk(int(args.probe * s.numel()), largest=False).indices] = 0
        mask = mask.to(torch.bfloat16)
        h = mlp_projections(layer)[2].register_forward_pre_hook(lambda m, inp, mask=mask: (inp[0] * mask,))
        sens[i] = calibration_loss(model, sub) - base
        h.remove()
        log(f"layer {i}: +{sens[i]:.4f}")
    sens_path.write_text(json.dumps(sens))

layers = dict(live_layers(model))
d_ff = {i: mlp_projections(l)[2].in_features for i, l in layers.items()}
keep_ratio = width_mod.keep_ratio_for_target(model, args.target)
uniform = {i: max(64, int(round(keep_ratio * d_ff[i] / 64)) * 64) for i in layers}
total_remove = sum(d_ff[i] - uniform[i] for i in layers)
for alpha in args.alphas:
    w = {i: max(sens[i], 1e-4) ** (-alpha) for i in layers}
    lo, hi = 0.0, 10.0  # bisection on the scale so the clipped fractions remove the same number of channels
    for _ in range(60):
        c = (lo + hi) / 2
        rem = sum(min(args.hi, max(args.lo, c * w[i])) * d_ff[i] for i in layers)
        lo, hi = (c, hi) if rem < total_remove else (lo, c)
    frac = {i: min(args.hi, max(args.lo, c * w[i])) for i in layers}
    counts = {i: int(round((1 - frac[i]) * d_ff[i] / 64)) * 64 for i in layers}
    # fix rounding: remove more from the least sensitive layers, or give back to the most sensitive ones
    diff = sum(d_ff[i] - counts[i] for i in layers) - total_remove  # > 0: removed too many
    order = sorted(layers, key=lambda i: sens[i], reverse=diff > 0)
    for i in order * 4:
        if diff == 0:
            break
        counts[i] += 64 if diff > 0 else -64
        diff += -64 if diff > 0 else 64
    path = OUT / f"alloc_t{args.target}_a{alpha}.json"
    path.write_text(json.dumps(counts))
    log(f"alpha {alpha}: kept channels {min(counts.values())}-{max(counts.values())} "
        f"(uniform {uniform[min(layers)]}), removed {sum(d_ff[i] - counts[i] for i in layers)} vs {total_remove} -> {path.name}")
