"""Run the eval suite on every saved pruning recipe (plus dense), skipping results that already exist.

    python scripts/run_damage_map.py                       # all 8 models x (dense + 9 pruned configs)
    python scripts/run_damage_map.py --models Qwen/Qwen3-0.6B
Each configuration runs in its own process (scripts/run_eval.py), so GPU memory is freed between runs.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kdcore.models import PRUNED_MODELS  # noqa: E402
from kdcore.pruning.recipe import recipe_path, tag  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--models", nargs="+", default=PRUNED_MODELS)
p.add_argument("--methods", nargs="+", default=["width", "depth", "2:4"])
p.add_argument("--targets", nargs="+", type=float, default=[0.15, 0.25, 0.35, 0.45])
p.add_argument("--out_dir", default="results/eval")
args = p.parse_args()

configs = [("dense", None)] + [(m, t) for m in args.methods for t in ([None] if m == "2:4" else args.targets)]
env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
for name in args.models:
    for method, target in configs:
        out = Path(args.out_dir) / name.replace("/", "__") / f"{tag(method, target)}.json"
        if out.exists():
            continue
        if method != "dense" and not recipe_path(name, method, target).exists():
            print(f"[skip] {name} {method} {target}: no recipe (failed in prune_all?)", flush=True)
            continue
        cmd = [sys.executable, "scripts/run_eval.py", "--model", name, "--method", method, "--out_dir", args.out_dir]
        if target is not None:
            cmd += ["--target", str(target)]
        print(f"=== {name} | {method} {target or ''}", flush=True)
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        tail = [l for l in r.stdout.splitlines() if l.startswith(("done", "  "))]
        print("\n".join(tail[-9:]) if r.returncode == 0 else r.stderr[-2000:], flush=True)
