"""Damage measures shared by the damage map, candidate selection, recovery analysis and allocation.

kept(c)        of the suite items in capability c that the dense model answers correctly, the fraction a run still
               answers correctly. Damage = 1 - kept. Items the dense model already fails cannot show damage, so
               kept has no floor or ceiling effect.
recovered(c)   (kept_recovered - kept_pruned) / (1 - kept_pruned): how much of the lost ground recovery won back.
"""
import json
from pathlib import Path

from .suite import load_suite

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "results" / "eval"

_suite = None


def suite():
    global _suite
    if _suite is None:
        _suite = load_suite()
    return _suite


def categories():
    return list(dict.fromkeys(it["category"] for it in suite()))


def load_items(path):
    """Per-item results of one evaluation run (results/.../<tag>.json), or None if it does not exist."""
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8"))["items"] if path.exists() else None


def run_path(name, run_tag, eval_dir=EVAL_DIR):
    return Path(eval_dir) / name.replace("/", "__") / f"{run_tag}.json"


def kept(dense_items, items):
    """{capability: kept} for one run against its dense model."""
    out = {}
    for cat in categories():
        solved = [it["id"] for it in suite() if it["category"] == cat and dense_items[it["id"]]["correct"]]
        out[cat] = sum(items[i]["correct"] for i in solved) / len(solved) if solved else float("nan")
    return out


def accuracy(items):
    """{capability: accuracy} of one run."""
    out = {}
    for cat in categories():
        ids = [it["id"] for it in suite() if it["category"] == cat]
        out[cat] = sum(items[i]["correct"] for i in ids) / len(ids)
    return out


def mean(d):
    vals = [v for v in d.values() if v == v]  # skip NaN
    return sum(vals) / len(vals) if vals else float("nan")


def recovered(kept_pruned, kept_recovered):
    """{capability: share of the lost ground won back}; NaN where pruning lost nothing."""
    return {c: (kept_recovered[c] - kept_pruned[c]) / (1 - kept_pruned[c]) if kept_pruned[c] < 1 else float("nan")
            for c in kept_pruned}
