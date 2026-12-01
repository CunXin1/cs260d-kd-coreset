"""Live view of the recovery runs, refreshed every few seconds. Run it in its own terminal window:

    python scripts/watch_recovery.py            # Ctrl+C to quit
    python scripts/watch_recovery.py --every 10

Shows the current run and its phase (teacher answers / training step and ETA / evaluation), the GPU, every finished
run with mean kept before and after recovery, and the last lines of checkpoints/recovery_live.log (written by
scripts/run_recovery_grid.py).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kdcore.eval.damage import categories, kept, load_items, mean, run_path  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--every", type=int, default=5, help="seconds between refreshes")
args = p.parse_args()

LIVE = Path("checkpoints/recovery_live.log")
RESULTS = Path("results/recovery")
STEP = re.compile(r"(\d\d:\d\d:\d\d)   step (\d+)/(\d+)  loss ([\d.]+)")
cache = {}


def short(name):
    return name.split("/")[-1].replace("-Instruct-2512-BF16", "").replace("-it", "")


def clock(s):
    t = datetime.strptime(s, "%H:%M:%S")
    now = datetime.now()
    t = t.replace(year=now.year, month=now.month, day=now.day)
    return t if t <= now else t.replace(day=now.day - 1)


def finished():
    rows = []
    for f in sorted(RESULTS.glob("*/*/*.json")):
        key = (f, f.stat().st_mtime)
        if key not in cache:
            row = json.loads(f.read_text(encoding="utf-8"))
            if "items" not in row:
                continue
            dense, pruned = load_items(run_path(row["model"], "dense")), load_items(run_path(row["model"], f.parent.name))
            k0, k1 = kept(dense, pruned), kept(dense, row["items"])
            cache[key] = (short(row["model"]), f.parent.name, row["budget"], k0, k1, row.get("minutes"))
        rows.append(cache[key])
    return rows


def current(lines):
    start = max((i for i, l in enumerate(lines) if " === " in l and "=== exit" not in l), default=None)
    if start is None:
        return ["(nothing started yet)"]
    head, body = lines[start], lines[start + 1:]
    t0 = clock(head[:8])
    out = [f"NOW:   {head[13:]}", f"       started {head[:8]}, running {(datetime.now() - t0).seconds // 60} min"]
    if body and "=== exit" in body[-1]:
        out.append(f"       finished ({body[-1][9:]})")
        return out
    steps = [m for m in map(STEP.search, body) if m]
    trained = any("trained in" in l for l in body)
    if trained:
        evals = [l[9:].strip() for l in body if "items" in l and ("multiple choice" in l or "generation" in l)]
        out.append(f"       phase: EVALUATION on the 1,000 questions ({evals[-1] if evals else 'starting'})")
    elif steps:
        m = steps[-1]
        i, n = int(m.group(2)), int(m.group(3))
        first = next((l for l in body if "selected" in l), None)
        t_start = clock(first[:8]) if first else t0
        elapsed = (clock(m.group(1)) - t_start).total_seconds()
        eta = elapsed / i * (n - i) / 60 if i else 0
        bar = "#" * int(30 * i / n) + "-" * (30 - int(30 * i / n))
        out.append(f"       phase: TRAINING [{bar}] step {i}/{n}  loss {m.group(4)}  ~{eta:.0f} min left + ~15 min eval")
    elif any("selected" in l for l in body):
        out.append("       phase: TRAINING started (progress shows from step 20)")
    elif any("teacher" in head or "prompts" in l for l in body):
        out.append("       phase: TEACHER ANSWERS (dense model answering the prompts)")
    else:
        out.append("       phase: loading model / selecting data")
    return out


while True:
    lines = LIVE.read_text(encoding="utf-8", errors="replace").splitlines() if LIVE.exists() else []
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    screen = [f"RECOVERY LIVE   {datetime.now():%Y-%m-%d %H:%M:%S}   GPU: {gpu}", "=" * 100]
    screen += current(lines)
    screen += ["", "FINISHED RUNS   (mean kept = share of the dense model's correct answers still correct)",
               f"{'model':16s}{'setting':11s}{'budget':>7s}{'before':>8s}{'after':>8s}{'gain':>7s}   "
               + " ".join(f"{c[:5]:>6s}" for c in categories()) + "   min"]
    for m, s, b, k0, k1, mins in finished():
        screen.append(f"{m:16s}{s:11s}{b:>7d}{mean(k0):>8.2f}{mean(k1):>8.2f}{mean(k1) - mean(k0):>+7.2f}   "
                      + " ".join(f"{k1[c]:>6.2f}" for c in categories()) + f"   {mins}")
    if len(screen) and not finished():
        screen.append("(none yet)")
    screen += ["", "LAST LOG LINES", *[l[:110] for l in lines[-10:]]]
    os.system("cls" if os.name == "nt" else "clear")
    print("\n".join(screen), flush=True)
    time.sleep(args.every)
