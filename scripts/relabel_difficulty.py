"""Relabel the difficulty of one suite category by how many dense models answer each item correctly.

    python scripts/relabel_difficulty.py --category language
Dataset labels do not separate the language items (HellaSwag in-domain vs. zero-shot score the same, Winogrande
has none). Here an item is easy if all 8 dense PRUNED_MODELS get it right, medium if 6-7 do, hard if 5 or fewer.
The dataset label is kept in `difficulty_dataset`. Item ids and contents do not change, so existing results stay valid.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kdcore.eval.suite import load_suite, save_suite  # noqa: E402
from kdcore.models import PRUNED_MODELS  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--category", required=True)
p.add_argument("--easy", type=int, default=8, help="at least this many models correct -> easy")
p.add_argument("--medium", type=int, default=6, help="at least this many models correct -> medium, else hard")
args = p.parse_args()

results = [json.loads((Path("results/eval") / m.replace("/", "__") / "dense.json").read_text(encoding="utf-8"))["items"]
           for m in PRUNED_MODELS]
items = load_suite()
for it in items:
    if it["category"] != args.category:
        continue
    n = sum(r[it["id"]]["correct"] for r in results)
    it.setdefault("difficulty_dataset", it["difficulty"])
    it["difficulty"] = "easy" if n >= args.easy else "medium" if n >= args.medium else "hard"
    it["n_dense_correct"] = n
save_suite(items)
print(collections.Counter(it["difficulty"] for it in items if it["category"] == args.category))
