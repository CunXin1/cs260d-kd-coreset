"""Calibration-data ablation: does pruning with chat-format calibration keep more of an instruct model?

    python scripts/calib_ablation.py --model Qwen/Qwen3-1.7B --settings width:0.2 depth:0.1

For each setting, prune with C4 (plain web text) and with chat-format calibration (recovery-pool prompts answered
by the dense model in its chat template, `chat_calibration`), and evaluate on the full suite. Knowledge and
reasoning are also scored in cloze form (log-likelihood of each option's text instead of its letter) to tell
lost knowledge apart from a lost answer format. Writes results/ablations/calibration_<model>.json.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kdcore.data import wikitext_test  # noqa: E402
from kdcore.eval.runner import evaluate_suite, score_mc  # noqa: E402
from kdcore.eval.suite import load_suite  # noqa: E402
from kdcore.evaluate import perplexity  # noqa: E402
from kdcore.pruning import bos_first, load_calibration, load_model, prune  # noqa: E402
from kdcore.pruning.calibration import chat_calibration  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen3-1.7B")
p.add_argument("--settings", nargs="+", default=["width:0.2", "depth:0.1"])
p.add_argument("--calibs", nargs="+", default=["c4", "chat"])
args = p.parse_args()

suite = load_suite()
categories = list(dict.fromkeys(it["category"] for it in suite))
OPTION = re.compile(r"^[A-E]\. ")


def cloze(item):
    """The same multiple-choice item scored on the option texts: "<question>\\nAnswer:" + " <option text>"."""
    lines = item["pairs"][0][0].split("\n")
    options = [l for l in lines if OPTION.match(l)]
    if len(options) != len(item["pairs"]):
        return None  # an option spans several lines; skip
    stem = "\n".join(l for l in lines if not OPTION.match(l) and l != "Answer:") + "\nAnswer:"
    return {**item, "pairs": [[stem, " " + o[3:]] for o in options], "norm": True}


cloze_items = [c for it in suite if it["category"] in ("knowledge", "reasoning") for c in [cloze(it)] if c]


def evaluate(model, tok):
    res = evaluate_suite(model, tok, suite, log=lambda m: None)
    for it in cloze_items:
        res["cloze/" + it["id"]] = score_mc(model, tok, it)
    ppl = perplexity(model, bos_first(wikitext_test(tok, 8), tok), "cuda")
    return res, ppl


def kept(dense, run, ids):
    solved = [i for i in ids if dense[i]["correct"]]
    return sum(run[i]["correct"] for i in solved) / max(1, len(solved))


rows, results = {}, {}
for setting in ["dense"] + args.settings:
    for calib_name in (["-"] if setting == "dense" else args.calibs):
        t0 = time.time()
        model, tok = load_model(args.model)
        info = {}
        if setting != "dense":
            method, target = setting.split(":")
            calib = (chat_calibration(model, tok) if calib_name == "chat"
                     else load_calibration(tok, calib_name, n=64))
            info = prune(model, method, calib, target=float(target))
        res, ppl = evaluate(model, tok)
        key = f"{setting} | {calib_name}"
        results[key] = res
        rows[key] = {"ppl": round(ppl, 2), "removed_layers": info.get("removed_layers"),
                     "minutes": round((time.time() - t0) / 60, 1)}
        print(f"{key}: done in {rows[key]['minutes']} min, ppl {ppl:.2f}", flush=True)
        del model
        torch.cuda.empty_cache()

dense = results["dense | -"]
cloze_ids = {c: ["cloze/" + it["id"] for it in cloze_items if it["category"] == c] for c in ("knowledge", "reasoning")}
for key, res in results.items():
    acc = {c: sum(res[it["id"]]["correct"] for it in suite if it["category"] == c) /
           sum(it["category"] == c for it in suite) for c in categories}
    acc.update({f"{c}_cloze": sum(res[i]["correct"] for i in ids) / len(ids) for c, ids in cloze_ids.items()})
    k = {c: kept(dense, res, [it["id"] for it in suite if it["category"] == c]) for c in categories}
    k.update({f"{c}_cloze": kept(dense, res, ids) for c, ids in cloze_ids.items()})
    rows[key].update({"accuracy": {c: round(v, 3) for c, v in acc.items()}, "kept": {c: round(v, 3) for c, v in k.items()}})

out = Path("results/ablations") / f"calibration_{args.model.replace('/', '__')}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
cols = categories + ["knowledge_cloze", "reasoning_cloze"]
print("\nkept (of the items the dense model answers correctly, fraction still correct); accuracy for dense")
print(f"{'setting | calib':22s} {'ppl':>7s} " + " ".join(f"{c[:9]:>9s}" for c in cols))
for key, r in rows.items():
    vals = r["accuracy"] if key.startswith("dense") else r["kept"]
    print(f"{key:22s} {r['ppl']:7.2f} " + " ".join(f"{vals[c]:9.2f}" for c in cols))
print(f"-> {out}")
