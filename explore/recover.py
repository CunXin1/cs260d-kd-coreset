"""Prune (same options as run.py), recover with LoRA distillation from the dense model, evaluate, and append a row
to results/explore_mac/runs.jsonl (tag gets the recovery settings).

Training data: dense-model answers we already have, with the dense top-20 log-probs at every answer token:
  - the chat calibration pool (280 prompts, 40 per capability; top-k from one dense forward pass, cached),
  - the Mac teacher set (189 answers) minus the 84 held out for the fidelity proxy.
Answers that hit the 256-token generation limit are dropped (their end-of-turn token would be wrong).

    python explore/recover.py --tag w20_seq_ls --select wanda --recon ls --epochs 1
"""
import argparse
import time

import torch

from kdcore.recovery import distill_mac as distill
from lib import dense_reference, fid_data, free_memory, gen_items, load, log, mc_items, record, train_set
from pipeline import add_prune_args, evaluate, param_count, prune_model

p = argparse.ArgumentParser()
p.add_argument("--tag", required=True)
add_prune_args(p)
p.add_argument("--epochs", type=int, default=1)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--lora_r", type=int, default=16)
p.add_argument("--accum", type=int, default=8)
p.add_argument("--n_train", type=int, default=None, help="cap on training sequences (seeded random subset)")
p.add_argument("--train_repl", action="store_true", help="depth: also train the linear replacements")
p.add_argument("--eval_before", action="store_true")
p.add_argument("--gen", action="store_true")
args = p.parse_args()


T0 = time.time()
model, tok = load()
items = mc_items()
fdata = fid_data()
ref = dense_reference(model, tok, items, fdata, gen_items() if args.gen else None)
data = train_set(model)
if args.n_train and args.n_train < len(data):
    g = torch.Generator().manual_seed(0)
    data = [data[i] for i in torch.randperm(len(data), generator=g)[:args.n_train].tolist()]
free_memory()
n_dense = param_count(model)
model, tok, info = prune_model(model, tok, args)
n_block = param_count(model)
rtag = f"{args.tag}+lora_e{args.epochs}_n{len(data)}" + ("_repl" if args.train_repl else "")
row = {"tag": rtag, "args": vars(args), "removed_frac": round(1 - n_block / n_dense, 4),
       "block_M": round(n_block / 1e6, 1), **info}
if args.eval_before:
    row["before"] = evaluate(model, tok, ref, items, fdata, args.tag)

t = time.time()
model = distill.add_lora(model, r=args.lora_r, alpha=2 * args.lora_r)
if args.train_repl:
    for m in model.modules():
        if getattr(m, "replacement", False):
            for q in m.parameters():
                q.data = q.data.float()  # train the d x d replacement in fp32
                q.requires_grad_(True)
row["kd_loss"] = distill.train(model, data, epochs=args.epochs, accum=args.accum, lr=args.lr,
                               grad_ckpt=True, log=log, log_every=10)
model = model.merge_and_unload()
for m in model.modules():
    if getattr(m, "replacement", False):
        m.to(torch.bfloat16)
model.eval()
del data  # the training set and the optimizer state are not needed for evaluation
free_memory()  # without this, a hybrid run grew to 17GB and thrashed in swap during evaluation
row["train_min"] = round((time.time() - t) / 60, 1)
log(f"[{rtag}] LoRA trained in {row['train_min']} min")
row.update(evaluate(model, tok, ref, items, fdata, rtag, gen=args.gen))
row["total_min"] = round((time.time() - T0) / 60, 1)
record(row)
