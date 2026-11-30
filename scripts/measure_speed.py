"""Measure speed and memory of every dense model and pruning recipe, one after another on an otherwise idle GPU.

    python scripts/measure_speed.py                      # all PRUNED_MODELS x (dense + GRID) -> results/speed/
    python scripts/measure_speed.py --models Qwen/Qwen3-1.7B --reps 5

Speeds recorded during prune_all.py can be off by 2x when other programs (remote desktop streaming, a browser) use the
GPU or CPU, so run this with nothing else running. For 2:4 recipes it also measures the sparse tensor-core version
(`accelerate=True`), which checks whether 2:4 actually runs faster on this GPU.
"""
import argparse
import gc
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kdcore.models import PRUNED_MODELS  # noqa: E402
from kdcore.pruning import latency, load_model, summary  # noqa: E402
from kdcore.pruning.recipe import GRID, apply_recipe, recipe_path, tag  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--models", nargs="+", default=PRUNED_MODELS)
p.add_argument("--prompt_len", type=int, default=512)
p.add_argument("--gen_len", type=int, default=128)
p.add_argument("--reps", type=int, default=3)
p.add_argument("--out_dir", default="results/speed")
args = p.parse_args()

out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
table = ["# Speed and memory", "", f"Prefill of {args.prompt_len} tokens, greedy decoding of {args.gen_len} tokens, "
         f"batch 1, best of {args.reps}.", "", "| model | setting | prefill (s) | decode (tok/s) | speed-up | "
         "peak memory (GB) | block params (M) |", "|---|---|---|---|---|---|---|"]
for name in args.models:
    rows = {}
    for method, target in [("dense", None)] + GRID + [("2:4", "accelerated")]:
        accelerated = target == "accelerated"
        t = None if accelerated else target
        if method != "dense" and not recipe_path(name, method, t).exists():
            continue
        model, tok = load_model(name)
        try:
            if method != "dense":
                apply_recipe(model, torch.load(recipe_path(name, method, t), weights_only=False), accelerate=accelerated)
            r = {**latency(model, prompt_len=args.prompt_len, gen_len=args.gen_len, reps=args.reps),
                 "block_params_M": summary(model)["block_params_M"]}
        except Exception as e:  # e.g. sparse kernels unavailable on this platform
            r = {"error": repr(e)[:300]}
        key = "dense" if method == "dense" else tag(method, t) + ("_accelerated" if accelerated else "")
        rows[key] = r
        print(f"[{name} | {key}] {r}", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    (out_dir / f"{name.replace('/', '__')}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    base = rows.get("dense", {}).get("decode_tok_s")
    for key, r in rows.items():
        if "error" in r:
            table.append(f"| {name.split('/')[1]} | {key} | error: {r['error'][:60]} | | | | |")
        else:
            up = f"{r['decode_tok_s'] / base:.2f}x" if base else ""
            table.append(f"| {name.split('/')[1]} | {key} | {r['prefill_s']:.3f} | {r['decode_tok_s']:.1f} | {up} | "
                         f"{r['peak_mem_GB']:.1f} | {r['block_params_M']:.0f} |")
(out_dir / "speed.md").write_text("\n".join(table) + "\n", encoding="utf-8")
