"""Build the recovery prompt pool (data/recovery_pool.jsonl) from train splits. Deterministic for a given seed."""
import argparse
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kdcore.recovery.pool import POOL_PATH, build_pool, save_pool  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--n_per_capability", type=int, default=8000)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

records, dropped = build_pool(args.n_per_capability, args.seed)
assert len({r["id"] for r in records}) == len(records), "duplicate ids"
save_pool(records)
for cap, c in collections.Counter(r["capability"] for r in records).items():
    srcs = collections.Counter(r["source"] for r in records if r["capability"] == cap)
    print(f"{cap:12s} {c:5d}  {dict(srcs) if len(srcs) <= 4 else f'{len(srcs)} kinds'}")
print(f"total {len(records)} prompts, {dropped} dropped for overlap with the eval suite -> {POOL_PATH}")
