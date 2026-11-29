"""Preliminary experiment: which data should we use to recover a structurally pruned LM via distillation?

Pipeline (OPT-125M):
  1. Structured pruning: remove 50% of MLP channels in every layer (scored on 16 C4 calibration chunks).
  2. Compute per-sequence features of a 2000-chunk C4 pool with (teacher, pruned student).
  3. For each selection method, pick a budget of B chunks and run KD recovery for a fixed number of steps.
  4. Report perplexity on WikiText-2 test and held-out C4, plus the CRAIG gradient-approximation error.

Usage:  python scripts/run_prelim.py --out results/prelim.json
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kdcore import select  # noqa: E402
from kdcore.data import load_c4_splits, wikitext_test  # noqa: E402
from kdcore.distill import distill  # noqa: E402
from kdcore.evaluate import n_params, perplexity  # noqa: E402
from kdcore.features import kd_features  # noqa: E402
from kdcore.prune import prune_mlp_channels  # noqa: E402

ALL_METHODS = ["random_s0", "random_s1", "high_kl", "kmeans_emb", "craig_kd", "craig_kd_unweighted", "full_pool"]
# also available: damage_fl; append ":sN" to any method to change its training seed (e.g. high_kl:s1)

p = argparse.ArgumentParser()
p.add_argument("--model", default="facebook/opt-125m")
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else
               ("cuda" if torch.cuda.is_available() else "cpu"))
p.add_argument("--keep", type=float, default=0.5, help="fraction of MLP channels kept")
p.add_argument("--pool", type=int, default=2000)
p.add_argument("--budget", type=int, default=128)
p.add_argument("--seq_len", type=int, default=512)
p.add_argument("--steps", type=int, default=150)
p.add_argument("--batch_size", type=int, default=4)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--wiki_segments", type=int, default=40)
p.add_argument("--methods", nargs="+", default=ALL_METHODS)
p.add_argument("--out", default="results/prelim.json")
args = p.parse_args()
dev = torch.device(args.device)
out_path = Path(args.out)
out_path.parent.mkdir(parents=True, exist_ok=True)
cache_dir = out_path.parent / "cache"
cache_dir.mkdir(exist_ok=True)
results = {"config": vars(args), "runs": {}}


def log(msg):
    print(msg, flush=True)


def save():
    out_path.write_text(json.dumps(results, indent=2))


def evaluate(model):
    return {"ppl_wikitext": round(perplexity(model, wiki, dev), 3),
            "ppl_c4": round(perplexity(model, c4_heldout, dev), 3)}


torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(args.model)
log("loading data ...")
pool, calib, c4_heldout = load_c4_splits(tok, args.pool, args.seq_len)
wiki = wikitext_test(tok, args.wiki_segments)
log(f"pool {tuple(pool.shape)}, calib {tuple(calib.shape)}, c4 held-out {tuple(c4_heldout.shape)}, "
    f"wikitext {tuple(wiki.shape)}")

teacher = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(dev).eval()
for prm in teacher.parameters():
    prm.requires_grad_(False)
results["dense"] = {"params_M": round(n_params(teacher) / 1e6, 2), **evaluate(teacher)}
log(f"dense: {results['dense']}")
save()

pruned = prune_mlp_channels(copy.deepcopy(teacher), calib, args.keep, dev)
results["pruned_no_recovery"] = {"params_M": round(n_params(pruned) / 1e6, 2), **evaluate(pruned)}
log(f"pruned, no recovery: {results['pruned_no_recovery']}")
save()

feat_file = cache_dir / f"features_pool{args.pool}_keep{args.keep}.pt"
if feat_file.exists():
    feats = torch.load(feat_file)
else:
    t0 = time.time()
    feats = kd_features(teacher, pruned, pool, dev)
    torch.save(feats, feat_file)
    log(f"features computed in {time.time() - t0:.0f}s")


def choose(method):
    B = args.budget
    if method.startswith("random_s"):
        return select.random_subset(len(pool), B, seed=int(method[len("random_s"):]))
    if method == "high_kl":
        return select.top_k(feats["kl"], B)
    if method == "kmeans_emb":
        return select.kmeans_nearest(feats["emb"], B)
    if method == "craig_kd":
        return select.facility_location(feats["grad"], B)
    if method == "craig_kd_unweighted":
        idx, _ = select.facility_location(feats["grad"], B)
        return idx, None
    if method == "damage_fl":  # damage-weighted coverage, unweighted training
        idx, _ = select.facility_location(feats["grad"], B, point_weights=feats["kl"])
        return idx, None
    if method == "full_pool":
        return torch.arange(len(pool)), None
    raise ValueError(method)


for run_name in args.methods:
    # "name:sN" reruns a method with training seed N (selection unchanged), e.g. high_kl:s1
    method, _, train_seed = run_name.partition(":s")
    t0 = time.time()
    idx, weights = choose(method)
    info = {"n_selected": len(idx),
            "grad_error": round(select.gradient_error(feats["grad"], idx, weights), 4),
            "mean_kl_selected": round(float(feats["kl"][idx].mean()), 4),
            "max_weight": None if weights is None else int(weights.max())}
    if train_seed:
        seed = int(train_seed)
    elif method.startswith("random_s"):
        seed = int(method[len("random_s"):])
    else:
        seed = 0
    info["train_seed"] = seed
    log(f"[{run_name}] {info}")
    student = copy.deepcopy(pruned)
    hist = distill(student, teacher, pool[idx], dev, weights=weights, steps=args.steps,
                   batch_size=args.batch_size, lr=args.lr, seed=seed, log=log)
    info.update(evaluate(student))
    info["kd_loss_history"] = hist
    info["minutes"] = round((time.time() - t0) / 60, 1)
    results["runs"][run_name] = info
    save()
    log(f"[{run_name}] wikitext {info['ppl_wikitext']}  c4 {info['ppl_c4']}  ({info['minutes']} min)")
    del student
    if dev.type == "mps":
        torch.mps.empty_cache()

log("done")
