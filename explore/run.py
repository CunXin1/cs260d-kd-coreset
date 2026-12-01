"""One exploration run: prune Qwen3-1.7B with one variant, evaluate with the fast loop (optionally real generation),
and append a row to results/explore_mac/runs.jsonl.

    python explore/run.py --tag w20_wanda_ls --method width --select wanda --recon ls
    python explore/run.py --tag w20_team --method width --engine oneshot --recon bias   # kdcore width.prune as is
    python explore/run.py --tag d20_lin --method depth --replace linear
"""
import argparse
import time

from lib import dense_reference, fid_data, gen_items, load, log, mc_items, record
from pipeline import add_prune_args, evaluate, param_count, prune_model

p = argparse.ArgumentParser()
p.add_argument("--tag", required=True)
add_prune_args(p)
p.add_argument("--gen", action="store_true", help="also run the generation subset (about 20-30 min)")
p.add_argument("--ref", default="local", choices=["local", "team"],
               help="team: per-item MC scoring and kept against the damage map's dense results")
args = p.parse_args()

T0 = time.time()
model, tok = load()
items = mc_items()
fdata = fid_data()
ref = dense_reference(model, tok, items, fdata, gen_items() if args.gen else None)  # cached after first use
n_dense = param_count(model)

t = time.time()
model, tok, info = prune_model(model, tok, args)
t_prune = time.time() - t
n_block = param_count(model)
log(f"[{args.tag}] pruned in {t_prune / 60:.1f} min: block params {n_block / 1e6:.1f}M "
    f"({1 - n_block / n_dense:.1%} removed)")
row = {"tag": args.tag, "args": vars(args), "removed_frac": round(1 - n_block / n_dense, 4),
       "block_M": round(n_block / 1e6, 1), "prune_min": round(t_prune / 60, 1), **info,
       **evaluate(model, tok, ref, items, fdata, args.tag, gen=args.gen, ref_team=args.ref == "team")}
row["total_min"] = round((time.time() - T0) / 60, 1)
record(row)
