"""Build the fixed evaluation suite (data/eval_suite.jsonl) from the HF datasets. Deterministic for a given seed."""
import argparse
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kdcore.eval.suite import SUITE_PATH, build_suite, save_suite  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

items = build_suite(args.seed)
assert len({it["id"] for it in items}) == len(items), "duplicate item ids"
save_suite(items)
counts = collections.Counter((it["category"], it["difficulty"]) for it in items)
for cat in dict.fromkeys(it["category"] for it in items):
    row = {d: counts[(cat, d)] for d in ("easy", "medium", "hard", "unlabeled") if counts[(cat, d)]}
    print(f"{cat:12s} {sum(row.values()):4d}  {row}")
print(f"total {len(items)} items -> {SUITE_PATH}")
