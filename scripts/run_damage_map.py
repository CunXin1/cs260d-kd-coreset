"""Run the eval suite on every saved pruning recipe (plus dense), skipping results that already exist.

    python scripts/run_damage_map.py                       # every PRUNED_MODELS model x (dense + the 7 GRID configs)
    python scripts/run_damage_map.py --models Qwen/Qwen3-1.7B
Each configuration runs in its own process (scripts/run_eval.py), so GPU memory is freed between runs.

Levels of a method run from low to high. Once a level has collapsed (mean `kept` over the 7 capabilities below
--collapse, i.e. the model has lost most of what it could do), the higher levels of that method are not
evaluated: a collapsed model pruned further says nothing new. They are listed in results/eval/<model>/skipped.json.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kdcore.eval.suite import load_suite  # noqa: E402
from kdcore.models import PRUNED_MODELS  # noqa: E402
from kdcore.pruning.recipe import GRID, recipe_path, tag  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--models", nargs="+", default=PRUNED_MODELS)
p.add_argument("--out_dir", default="results/eval")
p.add_argument("--collapse", type=float, default=0.3, help="mean kept below which higher levels are skipped")
p.add_argument("--no_skip", action="store_true", help="evaluate every level, even after a collapse")
args = p.parse_args()

suite = load_suite()
categories = list(dict.fromkeys(it["category"] for it in suite))


def mean_kept(dense_path, path):
    """Mean over capabilities of: of the items the dense model answers correctly, the fraction still correct."""
    dense = json.loads(dense_path.read_text(encoding="utf-8"))["items"]
    pruned = json.loads(path.read_text(encoding="utf-8"))["items"]
    per_cap = []
    for cat in categories:
        solved = [it["id"] for it in suite if it["category"] == cat and dense[it["id"]]["correct"]]
        if solved:
            per_cap.append(sum(pruned[i]["correct"] for i in solved) / len(solved))
    return sum(per_cap) / len(per_cap)


configs = [("dense", None)] + sorted(GRID, key=lambda c: (c[0], c[1] or 0))  # each method from low to high
env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
for name in args.models:
    model_dir = Path(args.out_dir) / name.replace("/", "__")
    collapsed, skipped = {}, {}
    for method, target in configs:
        out = model_dir / f"{tag(method, target)}.json"
        if method in collapsed and not out.exists():
            skipped[tag(method, target)] = f"{method} collapsed at {collapsed[method]}"
            print(f"[skip] {name} {method} {target}: collapsed at {collapsed[method]}", flush=True)
            continue
        if not out.exists():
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
        if method in ("width", "depth") and method not in collapsed and out.exists():
            k = mean_kept(model_dir / "dense.json", out)
            if k < args.collapse and not args.no_skip:
                collapsed[method] = f"{int(target * 100)}% (mean kept {k:.2f})"
    if skipped:
        (model_dir / "skipped.json").write_text(json.dumps(skipped, indent=1), encoding="utf-8")
