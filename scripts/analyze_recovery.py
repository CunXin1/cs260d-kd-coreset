"""Analyze the recovery runs: how much of what pruning broke comes back, per capability, budget and allocation rule.

    python scripts/analyze_recovery.py          # -> results/recovery/summary.md, curves.png, rules.png

For each run: kept before recovery (the pruned setting) and after, and the recovered fraction
(kept_after - kept_before) / (1 - kept_before) per capability. Recovery laws: for each model, setting and
capability, a least-squares fit of the recovered fraction against log2(budget); the slope says how much one doubling
of the data buys.
"""
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kdcore.eval.damage import categories, kept, load_items, mean, recovered, run_path  # noqa: E402

ROOT = Path("results/recovery")
runs = []
for f in sorted(ROOT.glob("*/*/*.json")):
    if re.search(r"_ep[\d.]+|_r\d+", f.stem):  # training-recipe variants (more epochs, LoRA rank) stay out of the laws
        continue
    row = json.loads(f.read_text(encoding="utf-8"))
    if "items" not in row:
        continue
    name, setting = row["model"], f.parent.name
    dense, pruned = load_items(run_path(name, "dense")), load_items(run_path(name, setting))
    if dense is None or pruned is None:
        continue
    k0, k1 = kept(dense, pruned), kept(dense, row["items"])
    runs.append({"model": name, "short": name.split("/")[1].replace("-Instruct-2512-BF16", "").replace("-it", ""),
                 "setting": setting, "rule": row["rule"], "budget": row["budget"], "kept_before": k0,
                 "kept_after": k1, "recovered": recovered(k0, k1), "minutes": row.get("minutes")})
if not runs:
    sys.exit("no finished recovery runs in results/recovery/")

cats = categories()
lines = ["# Recovery results", "", "Mean kept over the 7 capabilities before and after recovery, and the recovered "
         "fraction of the lost ground per capability.", "",
         "| model | setting | rule | budget | kept before | kept after | " + " | ".join(cats) + " |",
         "|---|---|---|---|---|---|" + "---|" * len(cats)]
for r in sorted(runs, key=lambda r: (r["model"], r["setting"], r["rule"], r["budget"])):
    lines.append(f"| {r['short']} | {r['setting']} | {r['rule']} | {r['budget']} | {mean(r['kept_before']):.2f} | "
                 f"{mean(r['kept_after']):.2f} | " + " | ".join(f"{r['recovered'][c]:.2f}" for c in cats) + " |")

# recovery laws: recovered fraction ~ a + b * log2(budget), per (model, setting, capability), proportional rule
lines += ["", "## Recovery laws", "", "Least-squares fit recovered = a + b · log2(budget) on the budget sweep; b is "
          "the gain per doubling of the recovery data.", "", "| model | setting | " + " | ".join(cats) + " |",
          "|---|---|" + "---|" * len(cats)]
sweep = defaultdict(list)
for r in runs:
    if r["rule"] == "proportional":
        sweep[(r["short"], r["setting"])].append(r)
for (short, setting), rs in sorted(sweep.items()):
    if len({r["budget"] for r in rs}) < 2:
        continue
    slopes = []
    for c in cats:
        xs = np.array([math.log2(r["budget"]) for r in rs])
        ys = np.array([r["recovered"][c] for r in rs])
        ok = ~np.isnan(ys)
        slopes.append(np.polyfit(xs[ok], ys[ok], 1)[0] if ok.sum() >= 2 else float("nan"))
    lines.append(f"| {short} | {setting} | " + " | ".join(f"{s:+.3f}" for s in slopes) + " |")
(ROOT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

# curves: mean kept vs. budget, one line per (model, setting)
fig, ax = plt.subplots(figsize=(6, 4))
for (short, setting), rs in sorted(sweep.items()):
    rs = sorted(rs, key=lambda r: r["budget"])
    xs = [0] + [r["budget"] for r in rs]
    ys = [mean(rs[0]["kept_before"])] + [mean(r["kept_after"]) for r in rs]
    ax.plot(range(len(xs)), ys, "o-", label=f"{short} {setting}")
    ax.set_xticks(range(len(xs)), ["pruned"] + [f"{x // 1000}k" for x in xs[1:]])
ax.set_ylabel("mean kept")
ax.set_ylim(0, 1)
ax.legend(fontsize=6)
fig.tight_layout()
fig.savefig(ROOT / "curves.png", dpi=120)

# allocation rules at one budget
by_rule = defaultdict(dict)
for r in runs:
    by_rule[(r["short"], r["setting"], r["budget"])][r["rule"]] = mean(r["kept_after"])
compared = {k: v for k, v in by_rule.items() if len(v) >= 2}
if compared:
    fig, ax = plt.subplots(figsize=(6, 3.5))
    rules = ["uniform", "proportional", "highest_damage", "coverage"]
    for i, (k, v) in enumerate(sorted(compared.items())):
        ax.bar([i + 0.2 * j for j in range(len(rules))], [v.get(rule, np.nan) for rule in rules], width=0.2,
               color=["grey", "tab:blue", "tab:orange", "tab:green"], label=rules if i == 0 else None)
    ax.set_xticks([i + 0.3 for i in range(len(compared))], [f"{k[0]}\n{k[1]} {k[2]}" for k in sorted(compared)],
                  fontsize=7)
    ax.set_ylabel("mean kept after recovery")
    ax.legend(rules, fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "rules.png", dpi=120)
print((ROOT / "summary.md").read_text(encoding="utf-8")[:3000])
