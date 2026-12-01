"""Recover one pruned setting with LoRA on stored teacher answers, then evaluate it on the suite.

    python scripts/recover.py --model Qwen/Qwen3-1.7B --method width --target 0.3 --budget 4000 --rule proportional
    python scripts/recover.py --model Qwen/Qwen3-8B --method 2:4 --budget 1000 --rule coverage --kd_weight 0.5
Needs the pruning recipe (scripts/prune_all.py), the teacher answers (scripts/generate_teacher.py) and, for the
damage-aware rules, the damage-map results of this setting (scripts/run_damage_map.py).

Writes results/recovery/<model>/<tag>/<rule>_<budget>[_kd<w>].json (selection, training loss, suite results) and
saves the LoRA adapter to checkpoints/recovered/<model>/<tag>/<run>/.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kdcore.eval.runner import evaluate_suite, summarize  # noqa: E402
from kdcore.eval.suite import load_suite  # noqa: E402
from kdcore.models import PRUNED_MODELS  # noqa: E402
from kdcore.pruning import load_model, summary  # noqa: E402
from kdcore.pruning.recipe import ROOT, apply_recipe, recipe_path, tag  # noqa: E402
from kdcore.recovery.allocate import CAPABILITIES, RULES, capability_damage, select  # noqa: E402
from kdcore.recovery.pool import load_pool  # noqa: E402
from kdcore.recovery.teacher import load_teacher, sample_prompts  # noqa: E402
from kdcore.recovery.train import add_lora, examples, finalize, score_prompts, train  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", required=True, choices=PRUNED_MODELS)
p.add_argument("--method", required=True, choices=["width", "depth", "2:4"])
p.add_argument("--target", type=float, default=None)
p.add_argument("--budget", type=int, default=4000, help="number of training prompts")
p.add_argument("--rule", default="proportional", choices=RULES)
p.add_argument("--n_per_capability", type=int, default=1000,
               help="candidate prompts per capability (the teacher prompt set, scripts/generate_teacher.py)")
p.add_argument("--epochs", type=float, default=1.0)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--grad_accum", type=int, default=8)
p.add_argument("--lora_r", type=int, default=16)
p.add_argument("--kd_weight", type=float, default=0.0, help="weight of the top-k KL term (0 = answers only)")
p.add_argument("--max_len", type=int, default=1024)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--no_eval", action="store_true")
args = p.parse_args()

t0 = time.time()
setting = tag(args.method, args.target)
run = f"{args.rule}_{args.budget}" + (f"_kd{args.kd_weight}" if args.kd_weight else "") + \
      (f"_seed{args.seed}" if args.seed else "") + (f"_ep{args.epochs:g}" if args.epochs != 1 else "") + \
      (f"_r{args.lora_r}" if args.lora_r != 16 else "")
log = lambda m: print(m, flush=True)  # noqa: E731

model, tok = load_model(args.model)
recipe = torch.load(recipe_path(args.model, args.method, args.target), weights_only=False)
apply_recipe(model, recipe)

teacher = load_teacher(args.model)
pool = [r for r in sample_prompts(load_pool(), CAPABILITIES, args.n_per_capability) if r["id"] in teacher]
data_all = examples(tok, pool, teacher, max_len=args.max_len)
usable = {ex["id"] for ex in data_all}
pool = [r for r in pool if r["id"] in usable]
log(f"{args.model} | {setting} | {len(pool)} usable teacher answers")

damage = capability_damage(args.model, args.method, args.target) if args.rule != "uniform" else {}
scores = None
if args.rule in ("highest_damage", "coverage"):
    log("scoring prompts with the pruned student ...")
    scores = score_prompts(model, data_all)
chosen, alloc = select(pool, args.budget, args.rule, damage, scores, seed=args.seed)
ids = {r["id"] for r in chosen}
data = [ex for ex in data_all if ex["id"] in ids]
log(f"selected {len(data)}: {alloc}")

model = add_lora(model, r=args.lora_r)
history = train(model, tok, data, epochs=args.epochs, lr=args.lr, grad_accum=args.grad_accum,
                kd_weight=args.kd_weight, seed=args.seed, log=log)
adapter = ROOT / "checkpoints" / "recovered" / args.model.replace("/", "__") / setting / run
model.save_pretrained(adapter)
model = finalize(model, recipe)
log(f"trained in {(time.time() - t0) / 60:.1f} min -> {adapter}")

row = {"model": args.model, "method": args.method, "target": args.target, "rule": args.rule, "budget": args.budget,
       "args": vars(args), "damage": damage, "allocation": alloc, "loss": history, "size": summary(model)}
if not args.no_eval:
    items = load_suite()
    results = evaluate_suite(model, tok, items, log=log)
    row.update({"summary": summarize(items, results), "items": results})
row["minutes"] = round((time.time() - t0) / 60, 1)
out = ROOT / "results" / "recovery" / args.model.replace("/", "__") / setting / f"{run}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(row, indent=1, ensure_ascii=False), encoding="utf-8")
log(f"done in {row['minutes']} min -> {out}")
if "summary" in row:
    for cat, d in row["summary"].items():
        log(f"  {cat:12s} {d['all']['acc']:.3f}")
