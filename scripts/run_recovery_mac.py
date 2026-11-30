"""Mac pilot of recovery (Apple MPS, 16GB): prune a model, then recover it by offline distillation from its dense self
with LoRA. The team pipeline for the real runs is scripts/recover.py (4090); this script is the small first run
reported in results/recovery_mac/README.md.

    PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6 python scripts/run_recovery_mac.py --method depth --target 0.2 --calib c4 \
        --n_prompts 240 --eval_per_cat 40 --teacher_batch 8 --gen_batch 16      # the reported run
    python scripts/run_recovery_mac.py ... --n_prompts 14 --epochs 1 --accum 2 --eval_per_cat 3      # smoke test

Steps; each result is written as soon as it exists:
  1. Teacher set. The dense model answers n prompts from data/recovery_pool.jsonl (uniform over the capabilities),
     and its top-k log-probs are stored in checkpoints/teacher_mac/ (reused by every pruning setting of the model).
  2. Prune with the local recipe (checkpoints/pruned/), the committed depth recipe (results/pruning/ for chat
     calibration, results/pruning_<calib>/ otherwise), or afresh with --calib.
  3. Evaluate the pruned model on the suite, and its KL to the teacher on the training set ("damage").
  4. LoRA distillation (kdcore/recovery/distill_mac.py).
  5. Evaluate again. Dense scores are re-summarized from results/eval/<model>/dense.json on the same items.
Writes results/recovery_mac/<model>/<tag>_n<n>.json; the LoRA adapter goes to checkpoints/recovery_mac/.
"""
import argparse
import collections
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kdcore.eval.runner import evaluate_suite, summarize  # noqa: E402
from kdcore.eval.suite import load_suite  # noqa: E402
from kdcore.pruning import depth, load_model, prune, summary  # noqa: E402
from kdcore.pruning.calibration import get_calibration  # noqa: E402
from kdcore.pruning.recipe import DEFAULT_CALIB, apply_recipe, channels_from_b64, recipe_path, tag  # noqa: E402
from kdcore.recovery import distill_mac as distill  # noqa: E402
from kdcore.recovery.teacher_mac import build_teacher_set, load_pool, sample_prompts  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen3-1.7B")
p.add_argument("--method", default="depth", choices=["width", "depth", "2:4"])
p.add_argument("--target", type=float, default=0.2)
p.add_argument("--calib", default=DEFAULT_CALIB, help="pruning calibration: chat (main runs) or c4 (ablation)")
p.add_argument("--n_prompts", type=int, default=1000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--top_k", type=int, default=20)
p.add_argument("--epochs", type=int, default=2)
p.add_argument("--accum", type=int, default=8, help="sequences per optimizer step")
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--lora_r", type=int, default=16)
p.add_argument("--categories", nargs="*", default=None, help="eval categories (default: all; instruction needs lm_eval)")
p.add_argument("--eval_per_cat", type=int, default=None, help="evaluate only the first N items per category (smoke)")
p.add_argument("--gen_batch", type=int, default=32, help="eval batch for 256-token generation (scaled for longer)")
p.add_argument("--teacher_batch", type=int, default=32)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else
               ("mps" if torch.backends.mps.is_available() else "cpu"))
p.add_argument("--grad_ckpt", type=int, default=None, help="gradient checkpointing (default: on for mps, off otherwise)")
args = p.parse_args()
if args.grad_ckpt is None:
    args.grad_ckpt = int(args.device == "mps")
if args.method == "2:4":
    args.target = None

slug = args.model.replace("/", "__")
run_tag = f"{tag(args.method, args.target, args.calib)}_n{args.n_prompts}" + (f"_s{args.seed}" if args.seed else "")
out_path = ROOT / "results" / "recovery_mac" / slug / f"{run_tag}.json"
out_path.parent.mkdir(parents=True, exist_ok=True)
teacher_path = ROOT / "checkpoints" / "teacher_mac" / f"{slug}_n{args.n_prompts}_s{args.seed}_k{args.top_k}.pt"
adapter_dir = ROOT / "checkpoints" / "recovery_mac" / slug / run_tag
res = {"config": vars(args), "timing_min": {}}
T0 = time.time()


def log(msg):
    print(msg, flush=True)


def save():
    out_path.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


def lap(name, t):
    res["timing_min"][name] = round((time.time() - t) / 60, 1)
    save()


# ------------------------------------------------------------------ eval items and dense reference
cats = args.categories or ["knowledge", "reasoning", "language", "math", "calculation", "code", "instruction"]
if "instruction" in cats and importlib.util.find_spec("lm_eval") is None:
    cats = [c for c in cats if c != "instruction"]
    log("lm_eval is not installed: skipping the instruction-following category")
items = load_suite(categories=cats)
if args.eval_per_cat:
    seen = collections.Counter()
    items = [it for it in items if (seen.update([it["category"]]) or seen[it["category"]] <= args.eval_per_cat)]
dense_file = ROOT / "results" / "eval" / slug / "dense.json"
if dense_file.exists():
    res["dense"] = summarize(items, json.loads(dense_file.read_text(encoding="utf-8"))["items"])
res["eval_items"] = len(items)


def evaluate(model, name):
    t = time.time()
    r = evaluate_suite(model, tok, items, batch_size=args.gen_batch, log=log)
    res[name] = summarize(items, r)
    res[name + "_outputs"] = {k: v.get("output", "")[:600] for k, v in r.items() if "output" in v}
    distill.free_memory()
    lap(f"eval_{name}", t)
    log(f"[{name}] " + "  ".join(f"{c}={d['all']['acc']:.3f}" for c, d in res[name].items()))


def damage(model, name):
    t = time.time()
    kl = distill.kd_divergence(model, data)
    by_cap = collections.defaultdict(list)
    for ex, v in zip(data, kl):
        by_cap[ex["capability"]].append(v)
    res[name] = {"mean": round(sum(kl) / len(kl), 4),
                 **{c: round(sum(v) / len(v), 4) for c, v in sorted(by_cap.items())}}
    res[name + "_per_example"] = {ex["id"]: round(v, 4) for ex, v in zip(data, kl)}
    distill.free_memory()
    lap(name, t)
    log(f"[{name}] {res[name]}")


# ------------------------------------------------------------------ 1. teacher set
model, tok = load_model(args.model, device=args.device)
log(f"{args.model} on {args.device} | {args.method} {args.target} | {args.n_prompts} prompts | eval {len(items)} items")
t = time.time()
if teacher_path.exists():
    cache = torch.load(teacher_path, weights_only=False)
    log(f"teacher set loaded from {teacher_path}")
else:
    records = sample_prompts(load_pool(), args.n_prompts, seed=args.seed)
    data_, stats = build_teacher_set(model, tok, records, k=args.top_k, batch_size=args.teacher_batch, log=log)
    cache = {"data": data_, "stats": stats}
    teacher_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, teacher_path)
data = cache["data"]
res["teacher"] = {"kept": len(data), "stats": cache["stats"],
                  "mean_answer_tokens": round(sum(len(d["answer_ids"]) for d in data) / len(data), 1)}
distill.free_memory()
lap("teacher", t)

# ------------------------------------------------------------------ 2. prune
t = time.time()
pruning_dir = "pruning" if args.calib == DEFAULT_CALIB else f"pruning_{args.calib}"
committed = ROOT / "results" / pruning_dir / slug / f"{tag(args.method, args.target)}.json"
local = recipe_path(args.model, args.method, args.target, args.calib)
if local.exists():
    info = torch.load(local, weights_only=False)
    apply_recipe(model, info)
    source = str(local)
elif args.method == "depth" and committed.exists():
    info = {"removed_layers": json.loads(committed.read_text())["removed_layers"]}
    depth.apply(model, info["removed_layers"])
    source = str(committed.relative_to(ROOT))
else:
    calib = get_calibration(model, tok, args.calib, n=64)  # model is still dense here
    info = prune(model, args.method, calib, **({"target": args.target} if args.method != "2:4" else {}))
    source = f"pruned here ({args.calib}, 64 chunks)"
    if args.method == "width" and committed.exists():  # same channels as the committed recipe?
        ref = json.loads(committed.read_text())["kept_channels"]
        ov = [len(set(channels_from_b64(ref[str(i)]["bits"], ref[str(i)]["n_dense"]).tolist()) & set(k.tolist()))
              / ref[str(i)]["n_kept"] for i, k in info["kept_channels"].items()]
        res["kept_channel_overlap_with_committed"] = {"mean": round(sum(ov) / len(ov), 4), "min": round(min(ov), 4)}
res["pruning"] = {"source": source, "calib": args.calib,
                  **{k: v for k, v in info.items() if k in ("keep_ratio", "removed_layers")},
                  **summary(model)}
del info
distill.free_memory()
lap("prune", t)
log(f"pruned: {res['pruning']}")

# ------------------------------------------------------------------ 3. before recovery
evaluate(model, "pruned")
damage(model, "kl_before")

# ------------------------------------------------------------------ 4. LoRA distillation
t = time.time()
model = distill.add_lora(model, r=args.lora_r, alpha=2 * args.lora_r)
res["trainable_params_M"] = round(sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6, 2)
res["kd_loss_history"] = distill.train(model, data, epochs=args.epochs, accum=args.accum, lr=args.lr,
                                       seed=args.seed, grad_ckpt=bool(args.grad_ckpt), log=log)
lap("train", t)
model.save_pretrained(adapter_dir)
model = model.merge_and_unload()
model.eval()

# ------------------------------------------------------------------ 5. after recovery
damage(model, "kl_after")
evaluate(model, "recovered")
if "dense" in res:
    res["retained"] = {stage: {c: round(res[stage][c]["all"]["acc"] / max(res["dense"][c]["all"]["acc"], 1e-9), 3)
                               for c in res["dense"]} for stage in ("pruned", "recovered")}
res["timing_min"]["total"] = round((time.time() - T0) / 60, 1)
save()
log(f"done in {res['timing_min']['total']} min -> {out_path}")
for c in res["recovered"]:
    d = res.get("dense", {}).get(c, {}).get("all", {}).get("acc")
    log(f"  {c:12s} dense {d if d is not None else '-':>6}  pruned {res['pruned'][c]['all']['acc']:.3f}"
        f"  recovered {res['recovered'][c]['all']['acc']:.3f}")
