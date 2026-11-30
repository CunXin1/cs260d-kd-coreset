"""Smoke test for kdcore.pruning: dense vs. width / depth / 2:4 on each model.

Reports block parameters, WikiText-2 perplexity on a few segments, latency, and one greedy answer.

    python scripts/prune_smoke.py --models Qwen/Qwen3-0.6B --out results/prune_smoke.json
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kdcore.data import wikitext_test  # noqa: E402
from kdcore.evaluate import perplexity  # noqa: E402
from kdcore.pruning import bos_first, latency, load_calibration, load_model, prune, summary  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--models", nargs="+", default=["Qwen/Qwen3-0.6B"], help="any of kdcore.models.PRUNED_MODELS")
p.add_argument("--methods", nargs="+", default=["dense", "width", "depth", "2:4"])
p.add_argument("--target", type=float, default=0.25, help="fraction of block params removed (width / depth)")
p.add_argument("--n_calib", type=int, default=32)
p.add_argument("--wiki_segments", type=int, default=4)
p.add_argument("--accelerate_24", action="store_true", help="convert 2:4 weights to sparse tensor-core format")
p.add_argument("--out", default="results/prune_smoke.json")
args = p.parse_args()

QUESTION = [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}]


@torch.no_grad()
def answer(model, tok, name):
    kw = {"enable_thinking": False} if "Qwen3" in name else {}
    ids = tok.apply_chat_template(QUESTION, add_generation_prompt=True, return_tensors="pt", return_dict=True, **kw)
    ids = ids.to(next(model.parameters()).device)
    out = model.generate(**ids, max_new_tokens=12, do_sample=False)
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


results = json.loads(Path(args.out).read_text()) if Path(args.out).exists() else {}
for name in args.models:
    for method in args.methods:
        t0 = time.time()
        model, tok = load_model(name)
        calib = load_calibration(tok, "c4", n=args.n_calib)
        info = {}
        if method == "width" or method == "depth":
            info = prune(model, method, calib, target=args.target)
        elif method == "2:4":
            info = prune(model, method, calib, accelerate=args.accelerate_24)
        info = {k: v for k, v in info.items() if k in ("keep_ratio", "removed_layers", "n_pruned", "n_accelerated")}
        row = {**summary(model), **info,
               "ppl_wikitext": round(perplexity(model, bos_first(wikitext_test(tok, args.wiki_segments), tok), "cuda"), 3),
               **latency(model, prompt_len=256, gen_len=64),
               "answer": answer(model, tok, name), "minutes": round((time.time() - t0) / 60, 1)}
        results.setdefault(name, {})[method] = row
        print(f"[{name} | {method}] {row}", flush=True)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))
        del model
        gc.collect()
        torch.cuda.empty_cache()
