"""Let a dense model answer recovery prompts offline (answers + top-20 log-probs), for later LoRA recovery.

    python scripts/generate_teacher.py --model Qwen/Qwen3-1.7B                     # 3000 prompts per capability
    python scripts/generate_teacher.py --model Qwen/Qwen3-8B --n_per_capability 500 --capabilities math code
Resumable: prompts already answered are skipped. Output: checkpoints/teacher/<model>/ (local, gitignored).
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kdcore.models import PRUNED_MODELS  # noqa: E402
from kdcore.pruning import load_model  # noqa: E402
from kdcore.recovery.allocate import CAPABILITIES  # noqa: E402
from kdcore.recovery.pool import load_pool  # noqa: E402
from kdcore.recovery.teacher import generate, load_teacher, teacher_dir  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", required=True, choices=PRUNED_MODELS)
p.add_argument("--capabilities", nargs="+", default=CAPABILITIES)
p.add_argument("--n_per_capability", type=int, default=3000,
               help="the same random prompts for every model (seeded), so teachers answer the same pool")
p.add_argument("--batch_size", type=int, default=None, help="default: fit free GPU memory")
p.add_argument("--top_k", type=int, default=20)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

pool = load_pool(capabilities=args.capabilities)
rng = random.Random(args.seed)
records = []
for cap in args.capabilities:
    group = [r for r in pool if r["capability"] == cap]
    records += rng.sample(group, min(args.n_per_capability, len(group)))

t0 = time.time()
model, tok = load_model(args.model)
print(f"{args.model}: {len(records)} prompts", flush=True)
n = generate(model, tok, args.model, records, batch_size=args.batch_size, k=args.top_k,
             log=lambda m: print(m, flush=True))
teacher = load_teacher(args.model)
stats = {}
for cap in args.capabilities:
    rs = [r for r in teacher.values() if r["capability"] == cap]
    judged = [r["correct"] for r in rs if r["correct"] is not None]
    stats[cap] = {"n": len(rs), "mean_tokens": round(sum(len(r["answer_ids"]) for r in rs) / max(1, len(rs)), 1),
                  "truncated": sum(r["truncated"] for r in rs),
                  "correct": round(sum(judged) / len(judged), 3) if judged else None}
(teacher_dir(args.model) / "stats.json").write_text(json.dumps(stats, indent=1))
print(f"{n} new answers in {(time.time() - t0) / 60:.1f} min")
for cap, s in stats.items():
    print(f"  {cap:12s} {s}")
