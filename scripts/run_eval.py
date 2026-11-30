"""Evaluate one model (dense or pruned) on the fixed suite (data/eval_suite.jsonl).

    python scripts/run_eval.py --model Qwen/Qwen3-0.6B
    python scripts/run_eval.py --model Qwen/Qwen3-8B --method width --target 0.25
Pruned models re-apply the saved recipe (scripts/prune_all.py) if there is one, otherwise they are pruned here.
Writes results/eval/<model>/<method>[_<target>].json with per-item results and a summary.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kdcore.eval.runner import evaluate_suite, summarize  # noqa: E402
from kdcore.eval.suite import load_suite  # noqa: E402
from kdcore.pruning import load_model, prune, summary  # noqa: E402
from kdcore.pruning.calibration import get_calibration  # noqa: E402
from kdcore.models import QUANTIZED_4BIT  # noqa: E402
from kdcore.pruning.recipe import apply_recipe, recipe_path, tag  # noqa: E402
import torch  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--method", default="dense", choices=["dense", "width", "depth", "2:4"])
p.add_argument("--target", type=float, default=None, help="fraction of block params removed (width / depth)")
p.add_argument("--calib", default="chat")
p.add_argument("--n_calib", type=int, default=64)
p.add_argument("--categories", nargs="*", default=None)
p.add_argument("--batch_size", type=int, default=None, help="generation batch; default: fit free GPU memory")
p.add_argument("--out_dir", default="results/eval")
args = p.parse_args()

t0 = time.time()
load_4bit = args.model in QUANTIZED_4BIT
model, tok = load_model(args.model, load_4bit=load_4bit)
info = {}
if args.method != "dense":
    path = recipe_path(args.model, args.method, args.target, args.calib)
    if path.exists():
        info = torch.load(path, weights_only=False)
        apply_recipe(model, info)
    else:
        calib = get_calibration(model, tok, args.calib, n=args.n_calib)
        kw = {"target": args.target} if args.method in ("width", "depth") else {}
        info = prune(model, args.method, calib, **kw)
    info = {k: v for k, v in info.items() if k in ("keep_ratio", "target", "removed_layers")}
items = load_suite(categories=args.categories)
print(f"{args.model} | {args.method} {args.target or ''} | {len(items)} items", flush=True)
results = evaluate_suite(model, tok, items, batch_size=args.batch_size, log=lambda m: print(m, flush=True))
summ = summarize(items, results)

out = Path(args.out_dir) / args.model.replace("/", "__") / f"{tag(args.method, args.target, args.calib)}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"model": args.model, "method": args.method, "target": args.target, "calib": args.calib,
                           "weights": "nf4" if load_4bit else "bf16",
                           "pruning": info, "size": summary(model), "minutes": round((time.time() - t0) / 60, 1),
                           "summary": summ, "items": results}, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")
for cat, d in summ.items():
    parts = "  ".join(f"{k}={v['acc']:.2f}({v['n']})" for k, v in d.items() if k != "all")
    print(f"  {cat:12s} {d['all']['acc']:.3f}   {parts}")
