"""Speed of the pruned shapes on this Mac (MPS), with nothing else running on the GPU. Speed depends only on the
shapes, so configurations are built structurally (weights sliced, layers skipped or linearly replaced) without
calibration. Prefill: one 512-token forward pass; decode: 128 greedy tokens after a 512-token prompt, batch 1.
Median of 5 runs after 2 warm-ups. Results: results/explore_mac/speed.json."""
import json
import statistics
import time

import torch

from lib import OUT, free_memory, load, log  # noqa: I001  (lib first: it puts the repo on sys.path)
from kdcore.pruning import depth as depth_mod
from kdcore.pruning.arch import decoder_layers, mlp_projections
from prune_lib import LinearBlock, _runs, _set_down, hybrid_keep, param_count

SEL = json.loads((OUT / "depth_select_chat64_t0.2.json").read_text())


@torch.no_grad()
def build(kind):
    model, tok = load()
    layers = decoder_layers(model)
    d_ff = layers[0].mlp.down_proj.in_features
    if kind == "width20":
        keep = {i: 4480 for i in range(len(layers))}  # the uniform count for 20% (see runs.jsonl)
        removed, linear = [], False
    elif kind.startswith("widthk"):  # alignment test: every layer keeps k channels
        keep = {i: int(kind[len("widthk"):]) for i in range(len(layers))}
        removed, linear = [], False
    elif kind == "depth20_lin":
        keep, removed, linear = {}, SEL["removed_layers"], True
    elif kind == "depth20_skip":
        keep, removed, linear = {}, SEL["removed_layers"], False
    elif kind.startswith("hybrid"):
        n = int(kind[len("hybrid"):])
        removed = sorted(SEL["removal_order"][:n])
        keep, linear = hybrid_keep(model, removed, 0.2, len(_runs(removed))), True
    else:
        keep, removed, linear = {}, [], False
    for i, n_keep in keep.items():
        if i in removed or n_keep >= d_ff:
            continue
        down = mlp_projections(layers[i])[2]
        idx = torch.arange(n_keep)
        _set_down(layers[i], idx, down.weight[:, :n_keep].float(), torch.zeros(down.out_features))
    for run in _runs(removed):
        d = layers[0].mlp.down_proj.out_features
        dev, dt = layers[0].mlp.down_proj.weight.device, layers[0].mlp.down_proj.weight.dtype
        for j in run:
            layers[j] = depth_mod.SkippedLayer(j, getattr(layers[j], "attention_type", None))
        if linear:
            layers[run[0]] = LinearBlock(torch.zeros(d, d, device=dev, dtype=dt), torch.zeros(d, device=dev, dtype=dt),
                                         run[0])
    return model, tok


@torch.no_grad()
def measure(model, reps=5, warm=2):
    dev = next(model.parameters()).device
    x = torch.randint(100, 20000, (1, 512), device=dev)
    pre, dec = [], []
    for k in range(warm + reps):
        torch.mps.synchronize()
        t0 = time.perf_counter()
        model(input_ids=x, use_cache=False)
        torch.mps.synchronize()
        t1 = time.perf_counter()
        model.generate(x, max_new_tokens=128, min_new_tokens=128, do_sample=False, pad_token_id=0,
                       top_p=None, top_k=None, temperature=None)
        torch.mps.synchronize()
        t2 = time.perf_counter()
        if k >= warm:
            pre.append(t1 - t0)
            dec.append(128 / max(t2 - t1 - (t1 - t0), 1e-6))
    return {"prefill_s": round(statistics.median(pre), 4), "decode_tok_s": round(statistics.median(dec), 1)}


import sys
kinds = sys.argv[1:] or ["dense", "width20", "hybrid2", "hybrid3", "depth20_lin", "depth20_skip"]
path = OUT / "speed.json"
out = json.loads(path.read_text()) if (len(sys.argv) > 1 and path.exists()) else {}
for kind in kinds:
    model, tok = build(kind)
    r = measure(model)
    r["block_M"] = round(param_count(model) / 1e6, 1)
    out[kind + ("_solo" if len(sys.argv) > 1 else "")] = r
    log(f"{kind:14s} {r}")
    del model
    free_memory()
    path.write_text(json.dumps(out, indent=1))
