"""Prune every model in PRUNED_MODELS with every method and level, and save the recipes.

    python scripts/prune_all.py                          # 6 models x GRID (width / depth at 3 levels + 2:4) = 42 recipes
    python scripts/prune_all.py --models Qwen/Qwen3-1.7B --methods width

For each configuration: checkpoints/pruned/<model>/<tag>.pt (full recipe, local) and results/pruning/<model>/<tag>.json
(recipe without 2:4 masks, size, WikiText-2 perplexity, latency). Existing recipes are skipped, so the run resumes.
"""
import argparse
import gc
import json
import sys
import time
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kdcore.data import wikitext_test  # noqa: E402
from kdcore.evaluate import perplexity  # noqa: E402
from kdcore.models import PRUNED_MODELS  # noqa: E402
from kdcore.pruning import bos_first, latency, live_layers, load_model, prune, summary  # noqa: E402
from kdcore.pruning.calibration import get_calibration  # noqa: E402
from kdcore.pruning.arch import mlp_projections  # noqa: E402
from kdcore.pruning.recipe import GRID, recipe_path, tag, to_json  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--models", nargs="+", default=PRUNED_MODELS)
p.add_argument("--methods", nargs="+", default=["width", "depth", "2:4"], help="subset of the methods in GRID")
p.add_argument("--calib", default="chat", help="chat (default, cached per model), c4, gsm8k, code, wikitext")
p.add_argument("--n_calib", type=int, default=64)
p.add_argument("--wiki_segments", type=int, default=8)
p.add_argument("--out_dir", default="results/pruning")
args = p.parse_args()


def measure(model, tok):
    return {**summary(model),
            "ppl_wikitext": round(perplexity(model, bos_first(wikitext_test(tok, args.wiki_segments), tok), "cuda"), 3),
            **latency(model, prompt_len=256, gen_len=64)}


def write(name, t, row):
    out = Path(args.out_dir) / name.replace("/", "__") / f"{t}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(row, indent=1), encoding="utf-8")


configs = [(m, t) for m, t in GRID if m in args.methods]
for name in args.models:
    todo = [(m, t) for m, t in configs if not recipe_path(name, m, t, args.calib).exists()]
    dense_json = Path(args.out_dir) / name.replace("/", "__") / "dense.json"
    if not todo and dense_json.exists():
        continue
    calib = None
    if not dense_json.exists():
        model, tok = load_model(name)
        write(name, "dense", {"model": name, "method": "dense", **measure(model, tok)})
        print(f"[{name} | dense] done", flush=True)
        del model
    for method, target in todo:
        t0 = time.time()
        model, tok = load_model(name)
        if calib is None:
            calib = get_calibration(model, tok, args.calib, n=args.n_calib)  # model is still dense here
        mlp_width = {i: mlp_projections(l)[2].in_features for i, l in live_layers(model)}
        try:
            kw = {"target": target} if method != "2:4" else {"return_masks": True}
            recipe = {"model": name, "calib": args.calib, "n_calib": args.n_calib, **prune(model, method, calib, **kw)}
            row = {**to_json(recipe, mlp_width), **measure(model, tok), "minutes": round((time.time() - t0) / 60, 1)}
            path = recipe_path(name, method, target, args.calib)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(recipe, path)
        except Exception as e:  # e.g. a level that width pruning cannot reach; record it and go on
            traceback.print_exc()
            row = {"model": name, "method": method, "target": target, "error": repr(e)}
        write(name, tag(method, target, args.calib), row)
        print(f"[{name} | {method} {target or ''}] " + json.dumps({k: v for k, v in row.items() if k in (
            "block_params_M", "live_layers", "keep_ratio", "removed_layers", "ppl_wikitext", "decode_tok_s", "error")}),
              flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
