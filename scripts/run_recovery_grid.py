"""Run the recovery grid: every model's two candidates (pick_candidates.py) at several budgets, plus the comparison of
allocation rules on a few models. Resumable: finished runs are skipped.

    python scripts/run_recovery_grid.py                                   # all models in candidates.json
    python scripts/run_recovery_grid.py --models Qwen/Qwen3-1.7B --budgets 1000 4000
    python scripts/run_recovery_grid.py --compare_models Qwen/Qwen3-1.7B mistralai/Ministral-3-3B-Instruct-2512-BF16
    python scripts/run_recovery_grid.py --dry_run                         # only list what would run

Teacher answers are generated first for any model that has none (scripts/generate_teacher.py). Each recovery run
is its own process (scripts/recover.py). Runs that are skipped or fail are listed in one table,
results/recovery/skipped.md, with the reason.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kdcore.recovery.allocate import CAPABILITIES, RULES  # noqa: E402
from kdcore.recovery.pool import load_pool  # noqa: E402
from kdcore.recovery.teacher import sample_prompts, teacher_dir  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--candidates", default="results/damage_map/candidates.json")
p.add_argument("--models", nargs="*", default=None, help="default: every model in the candidates file")
p.add_argument("--budgets", nargs="+", type=int, default=[4000, 1000, 2000], help="run in this order")
p.add_argument("--n_per_capability", type=int, default=1000, help="teacher prompts per capability")
p.add_argument("--rule", default="proportional", choices=RULES, help="rule for the budget sweep")
p.add_argument("--compare_models", nargs="*", default=[], help="models on which all four rules are compared")
p.add_argument("--compare_budget", type=int, default=4000)
p.add_argument("--kd_weight", type=float, default=0.5)
p.add_argument("--keys", nargs="+", default=["accuracy_first", "speed_first"], help="which candidates to recover")
p.add_argument("--override", nargs="*", default=[], metavar="MODEL=KEY=TAG",
               help="replace a candidate by another damage-map setting, e.g. google/gemma-4-E4B-it=accuracy_first=width_0.3")
p.add_argument("--dry_run", action="store_true")
args = p.parse_args()

cands = json.loads(Path(args.candidates).read_text(encoding="utf-8"))
for o in args.override:
    name, key, t = o.split("=")
    cands[name][key] = next(s for s in cands[name]["settings"] if s["tag"] == t)
models = args.models or list(cands)
env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
out_root = Path("results/recovery")
skipped = []


LIVE = Path("checkpoints/recovery_live.log")  # every line of every run, timestamped (scripts/watch_recovery.py)


def run(cmd, what):
    print(f"=== {what}", flush=True)
    if args.dry_run:
        return True
    LIVE.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    with LIVE.open("a", encoding="utf-8") as live:
        live.write(f"{time.strftime('%H:%M:%S')} === {what}\n")
        live.flush()
        proc = subprocess.Popen([sys.executable] + cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace")
        for line in proc.stdout:
            line = line.rstrip()
            if line and not any(s in line for s in ("Warning", "warnings.warn", "triton", "%|", "max_length")):
                lines.append(line)
                live.write(f"{time.strftime('%H:%M:%S')} {line}\n")
                live.flush()
        proc.wait()
        live.write(f"{time.strftime('%H:%M:%S')} === exit {proc.returncode}\n")
    tail = [l for l in lines if l.startswith(("done", "  ", "selected", "trained"))]
    print("\n".join(tail[-12:] if proc.returncode == 0 else lines[-30:]), flush=True)
    return proc.returncode == 0


jobs = []  # (model, candidate, budget, rule); one budget across all models before the next budget
for key in args.keys:
    for name in models:
        c = cands.get(name, {}).get(key)
        if not c or "method" not in c:
            skipped.append((name, key, "-", "-", (c or {}).get("note", "no candidate")))
    for b in args.budgets:
        jobs += [(name, cands[name][key], b, args.rule) for name in models
                 if "method" in cands.get(name, {}).get(key, {})]
for name in args.compare_models:
    c = cands[name]["accuracy_first"]
    jobs += [(name, c, args.compare_budget, rule) for rule in RULES if rule != args.rule]

wanted = {r["id"] for r in sample_prompts(load_pool(), CAPABILITIES, args.n_per_capability)}
for name in dict.fromkeys(j[0] for j in jobs):  # teacher answers first; generation resumes where it stopped
    index = teacher_dir(name) / "index.json"
    if not index.exists() or wanted - set(json.loads(index.read_text())):
        if not run(["scripts/generate_teacher.py", "--model", name, "--n_per_capability", str(args.n_per_capability)],
                   f"teacher answers: {name}"):
            skipped += [(name, "all", "-", "-", "teacher generation failed")]
            jobs = [j for j in jobs if j[0] != name]

for name, c, budget, rule in jobs:
    run_name = f"{rule}_{budget}" + (f"_kd{args.kd_weight}" if args.kd_weight else "")
    out = out_root / name.replace("/", "__") / c["tag"] / f"{run_name}.json"
    if out.exists():
        continue
    cmd = ["scripts/recover.py", "--model", name, "--method", c["method"], "--budget", str(budget),
           "--rule", rule, "--kd_weight", str(args.kd_weight), "--n_per_capability", str(args.n_per_capability)]
    if c["target"] is not None:
        cmd += ["--target", str(c["target"])]
    if not run(cmd, f"{name} | {c['tag']} | {rule} | {budget}"):
        skipped.append((name, c["tag"], rule, budget, "recover.py failed (see log)"))

if skipped and not args.dry_run:  # added to the rows of earlier invocations
    out_root.mkdir(parents=True, exist_ok=True)
    path = out_root / "skipped.md"
    header = ["# Recovery runs not done", "", "| model | setting | rule | budget | reason |", "|---|---|---|---|---|"]
    old = path.read_text(encoding="utf-8").splitlines()[len(header):] if path.exists() else []
    rows = list(dict.fromkeys(old + [f"| {m} | {s} | {r} | {b} | {why} |" for m, s, r, b, why in skipped]))
    path.write_text("\n".join(header + rows) + "\n", encoding="utf-8")
print(f"{len(jobs)} recovery runs planned, {len(skipped)} skipped")
