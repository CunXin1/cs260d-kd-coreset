"""Slide figures for the presentation, one message per figure -> results/figures/.

    python scripts/make_talk_figures.py

1_damage_overview      mean kept of every model x pruning setting (the whole damage map in one picture)
2_width_vs_depth       width degrades gradually, depth falls off a cliff
3_what_breaks_first    per-capability kept, averaged over the 6 models: code and instruction following break first
4_calibration          calibrating on web text (C4) vs. chat answers, Qwen3-1.7B width 20%
5_speed_vs_quality     what each method buys: decode speed-up and memory saved vs. mean kept
6_recovery             per-capability kept before and after LoRA recovery, every recovered setting so far
7_industrial_vs_ours   size vs. kept: NVIDIA Minitron and Mistral Ministral (pruned + distilled) vs. ours
Rerun after new recovery results; figure 6 and 7 pick them up.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kdcore.eval.damage import categories, kept, load_items, mean, run_path  # noqa: E402
from kdcore.models import PRUNED_MODELS  # noqa: E402
from kdcore.pruning.recipe import GRID, tag  # noqa: E402

OUT = Path("results/figures")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 13, "axes.titlesize": 16, "axes.titleweight": "bold", "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})
CATS = categories()
SHORT = {m: m.split("/")[1].replace("-Instruct-2512-BF16", "").replace("-it", "").replace("gemma-4-", "Gemma-4-")
         for m in PRUNED_MODELS}
COLOR = dict(zip(PRUNED_MODELS, ["#9ecae1", "#08519c", "#a1d99b", "#006d2c", "#fdae6b", "#d94801"]))
SETTINGS = [tag(m, t) for m, t in GRID]
LABEL = {s: (f"{s.split('_')[0]} {int(float(s.split('_')[1]) * 100)}%" if "_" in s else "2:4 (50%)") for s in SETTINGS}


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


# kept per model and setting (None = not run, i.e. skipped after a collapse)
K = {}
for m in PRUNED_MODELS:
    dense = load_items(run_path(m, "dense"))
    for s in SETTINGS:
        items = load_items(run_path(m, s))
        K[m, s] = kept(dense, items) if dense is not None and items is not None else None

# 1 damage overview
mat = np.array([[mean(K[m, s]) if K[m, s] else np.nan for s in SETTINGS] for m in PRUNED_MODELS])
fig, ax = plt.subplots(figsize=(11, 5))
im = ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
for i in range(len(PRUNED_MODELS)):
    for j in range(len(SETTINGS)):
        v = mat[i, j]
        ax.text(j, i, "skipped" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=12,
                color="grey" if np.isnan(v) else "black", fontweight="bold" if not np.isnan(v) else None)
ax.set_xticks(range(len(SETTINGS)), [LABEL[s] for s in SETTINGS])
ax.set_yticks(range(len(PRUNED_MODELS)), [SHORT[m] for m in PRUNED_MODELS])
ax.set_title("How much survives pruning (share of the dense model's correct answers)")
fig.colorbar(im, ax=ax, fraction=0.03, label="mean kept")
for sp in ax.spines.values():
    sp.set_visible(False)
save(fig, "1_damage_overview")

# 2 width vs depth
fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
for ax, method in zip(axs, ("width", "depth")):
    for m in PRUNED_MODELS:
        pts = [(0, 1.0)] + [(t, mean(K[m, tag(method, t)])) for mm, t in GRID if mm == method and K[m, tag(method, t)]]
        ax.plot(*zip(*pts), "o-", color=COLOR[m], lw=2.5, ms=7, label=SHORT[m])
    ax.axhspan(0, 0.3, color="red", alpha=0.07)
    ax.text(0.01, 0.12, "collapsed (< 0.3)", color="darkred", fontsize=11)
    ax.set_xlabel(f"fraction removed ({method})")
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4], ["0", "10%", "20%", "30%", "40%"])
    ax.set_title("Width: gradual decline" if method == "width" else "Depth: falls off a cliff")
    ax.set_ylim(0, 1.05)
axs[0].set_ylabel("mean kept")
axs[1].legend(fontsize=10, loc="upper right")
save(fig, "2_width_vs_depth")

# 3 what breaks first
fig, ax = plt.subplots(figsize=(10, 4.8))
groups = [("width_0.2", "width 20%", "#3182bd"), ("depth_0.1", "depth 10%", "#e6550d"), ("24", "2:4", "#756bb1")]
avg = {s: {c: np.mean([K[m, s][c] for m in PRUNED_MODELS if K[m, s]]) for c in CATS} for s, _, _ in groups}
order = sorted(CATS, key=lambda c: avg["width_0.2"][c])
x = np.arange(len(order))
for i, (s, lab, col) in enumerate(groups):
    ax.bar(x + (i - 1) * 0.27, [avg[s][c] for c in order], 0.27, label=lab, color=col)
ax.set_xticks(x, order)
ax.set_ylabel("mean kept (6 models)")
ax.set_ylim(0, 1)
ax.axhline(1, color="grey", ls=":", lw=1)
ax.set_title("What breaks first: code and instruction following")
ax.legend(ncol=3, fontsize=11, loc="upper left")
save(fig, "3_what_breaks_first")

# 4 calibration
abl = json.loads(Path("results/ablations/calibration_Qwen__Qwen3-1.7B.json").read_text(encoding="utf-8"))
fig, ax = plt.subplots(figsize=(10, 4.6))
x = np.arange(len(CATS))
for i, (key, lab, col) in enumerate([("width:0.2 | c4", "calibrated on web text (C4)", "#bdbdbd"),
                                     ("width:0.2 | chat", "calibrated on chat answers (ours)", "#31a354")]):
    vals = [abl[key]["kept"][c] for c in CATS]
    bars = ax.bar(x + (i - 0.5) * 0.38, vals, 0.38, label=lab, color=col)
    ax.bar_label(bars, fmt="%.2f", fontsize=9)
ax.set_xticks(x, CATS)
ax.set_ylim(0, 1.1)
ax.set_ylabel("kept")
ax.set_title("Calibration data decides what pruning keeps (Qwen3-1.7B, width 20%)")
ax.legend(fontsize=11, loc="upper left")
save(fig, "4_calibration")

# 5 speed vs quality: per setting, averaged over the models with speed results
sp = {m: json.loads(f.read_text(encoding="utf-8")) for m in PRUNED_MODELS
      if (f := Path("results/speed") / f"{m.replace('/', '__')}.json").exists()}
rows = []
for s in SETTINGS:
    ms = [m for m in sp if s in sp[m] and "error" not in sp[m][s] and K[m, s]]
    if ms:
        rows.append((s, np.mean([sp[m][s]["decode_tok_s"] / sp[m]["dense"]["decode_tok_s"] - 1 for m in ms]),
                     np.mean([1 - sp[m][s]["peak_mem_GB"] / sp[m]["dense"]["peak_mem_GB"] for m in ms]),
                     np.mean([mean(K[m, s]) for m in ms])))
fig, ax = plt.subplots(figsize=(11, 4.8))
x = np.arange(len(rows))
b1 = ax.bar(x - 0.2, [r[1] for r in rows], 0.4, label="decode speed-up", color="#e6550d")
b2 = ax.bar(x + 0.2, [r[2] for r in rows], 0.4, label="GPU memory saved", color="#3182bd")
ax.bar_label(b1, labels=[f"{v:+.0%}" for v in (r[1] for r in rows)], fontsize=10)
ax.bar_label(b2, labels=[f"{v:.0%}" for v in (r[2] for r in rows)], fontsize=10)
ax.set_xticks(x, [f"{LABEL[r[0]]}\nkept {r[3]:.2f}" for r in rows])
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.axhline(0, color="black", lw=0.8)
ax.set_title("What each method buys: depth = speed, width = memory, 2:4 = nothing (on our GPU)")
ax.legend(fontsize=11, loc="upper left")
save(fig, "5_speed_vs_quality")

# 6 recovery
runs = defaultdict(dict)
for f in sorted(Path("results/recovery").glob("*/*/proportional_*_kd0.5.json")):  # default recipe only
    row = json.loads(f.read_text(encoding="utf-8"))
    if "items" in row:
        runs[row["model"], f.parent.name][row["budget"]] = row["items"]
if runs:
    n = len(runs)
    fig, axs = plt.subplots(n, 1, figsize=(11, 4.6 * n), squeeze=False)
    for ax, ((m, s), by_b) in zip(axs[:, 0], sorted(runs.items())):
        dense = load_items(run_path(m, "dense"))
        series = [("after pruning, no recovery", kept(dense, load_items(run_path(m, s))), "#bdbdbd")]
        greens = ["#a1d99b", "#41ab5d", "#006d2c"]
        b = max(by_b)  # largest budget only: before vs. after
        series.append((f"after recovery ({b} examples)", kept(dense, by_b[b]), greens[1]))
        x = np.arange(len(CATS) + 1)
        w = 0.8 / len(series)
        for i, (lab, k, col) in enumerate(series):
            vals = [k[c] for c in CATS] + [mean(k)]
            bars = ax.bar(x + (i - (len(series) - 1) / 2) * w, vals, w, label=lab, color=col)
            ax.bar_label(bars, fmt="%.2f", fontsize=7)
        ax.set_xticks(x, CATS + ["MEAN"])
        ax.axhline(1, color="grey", ls=":", lw=1)
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("kept")
        ax.set_title(f"Recovery with LoRA on teacher answers: {SHORT[m]}, {LABEL.get(s, s)}")
        ax.legend(fontsize=10, ncol=len(series), loc="upper left")
    save(fig, "6_recovery")

# 7 industrial vs ours: size vs. kept; the upper left is better (smaller and keeps more)
fig, ax = plt.subplots(figsize=(13, 7.2))
ax.set_xlim(0, 1.0)
ax.set_ylim(0.5, 1.0)
# "better" corner
ax.add_patch(matplotlib.patches.Polygon([(0, 1.0), (0, 0.6), (0.5, 1.0)], closed=True, color="#31a354", alpha=0.08,
                                        zorder=0))
ax.annotate("", xy=(0.08, 0.745), xytext=(0.36, 0.585),
            arrowprops=dict(arrowstyle="-|>", color="#31a354", lw=3, mutation_scale=28))
ax.text(0.11, 0.6, "better:\nsmaller and\nkeeps more", color="#31a354", fontsize=15, fontweight="bold", ha="center",
        va="center", rotation=0)
for line in Path("results/damage_map/references.md").read_text(encoding="utf-8").splitlines():
    cells = [c.strip() for c in line.strip("|").split("|")]
    if len(cells) > 5 and re.fullmatch(r"\d+%", cells[3]):
        size, k = int(cells[3][:-1]) / 100, float(cells[4])
        nvidia = "Minitron" in cells[0]
        lab = cells[0].replace("Llama-3.1-", "").replace("-Base", "").replace("-Instruct-2512-BF16", "")
        parent = "Llama-3.1-8B" if nvidia else "Mistral Small 24B"
        col = "#76b900" if nvidia else "#fa520f"
        ax.scatter(size, k, s=420, color=col, marker="*", edgecolor="black", lw=0.8, zorder=4)
        ax.annotate(f"{lab}\n{'NVIDIA' if nvidia else 'Mistral AI'}, from {parent}", (size, k),
                    textcoords="offset points", xytext=(-18, 0) if nvidia else (18, 0), ha="right" if nvidia else "left", fontsize=12, va="center")
ours = []
for m, s_ in [("mistralai/Ministral-3-8B-Instruct-2512-BF16", "width_0.2"), ("Qwen/Qwen3-8B", "width_0.3")]:
    f = Path("results/speed") / f"{m.replace('/', '__')}.json"
    if not f.exists() or not K[m, s_]:
        continue
    spd = json.loads(f.read_text(encoding="utf-8"))
    size = spd[s_]["block_params_M"] / spd["dense"]["block_params_M"]
    k0 = mean(K[m, s_])
    ax.scatter(size, k0, s=220, color="white", edgecolor="#08519c", lw=2.5, zorder=4)
    name = f"{SHORT[m]}, {LABEL[s_].replace('width', 'width −')}".replace("− ", "−")
    if (m, s_) in runs:
        by_b = runs[m, s_]
        k1 = mean(kept(load_items(run_path(m, "dense")), by_b[max(by_b)]))
        ax.annotate("", (size, k1), (size, k0), arrowprops=dict(arrowstyle="-|>", color="#08519c", lw=2.5,
                                                                 mutation_scale=20, shrinkA=8, shrinkB=8), zorder=3)
        ax.scatter(size, k1, s=220, color="#08519c", edgecolor="black", lw=0.8, zorder=4)
        ax.annotate(f"ours: {name}\n+ {max(by_b)} recovery examples", (size, k1), textcoords="offset points",
                    xytext=(0, -66), ha="center", fontsize=12, color="#08519c", fontweight="bold")
        ax.annotate("pruned only", (size, k0), textcoords="offset points", xytext=(-16, -2), ha="right",
                    fontsize=11, color="#08519c", va="center")
    else:
        ax.annotate(f"ours: {name}\n(pruned only)", (size, k0), textcoords="offset points", xytext=(14, 12),
                    ha="left", fontsize=12, color="#08519c", va="center")
    # goal of the next stage (not a result): lose at most half as much ability as the share removed
    goal = 1 - (1 - size) / 2
    top = k1 if (m, s_) in runs else k0
    ax.annotate("", (size, goal), (size, top), arrowprops=dict(arrowstyle="-|>", color="#08519c", lw=2, ls="--",
                                                              mutation_scale=18, shrinkA=9, shrinkB=9), zorder=3)
    ax.scatter(size, goal, s=220, facecolor="#eef3fa", edgecolor="#08519c", lw=2, ls="--", zorder=4)
    ax.annotate(f"goal {goal:.0%}", (size, goal), textcoords="offset points", xytext=(14, 0), ha="left",
                va="center", fontsize=12, color="#08519c", fontweight="bold")
ax.scatter([], [], s=300, color="#bbbbbb", marker="*", edgecolor="black",
           label="industrial: pruned + distilled on billions of tokens")
ax.scatter([], [], s=160, facecolor="#eef3fa", edgecolor="#08519c", lw=2, ls="--",
           label="ours: goal of the next recovery stage")
ax.scatter([], [], s=160, color="white", edgecolor="#08519c", lw=2.5, label="ours: pruned only")
ax.scatter([], [], s=160, color="#08519c", edgecolor="black", label="ours: + recovery on a few thousand examples")
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.set_xlabel("model size relative to its parent  (smaller →  left)", fontsize=15)
ax.set_ylabel("ability kept vs. its parent", fontsize=15)
ax.tick_params(labelsize=13)
ax.grid(color="#eeeeee", lw=1)
ax.set_title("Industrial pruning vs. ours", fontsize=24, pad=16)
ax.legend(fontsize=11, loc="lower right", frameon=False, ncol=2, columnspacing=1.2)
save(fig, "7_industrial_vs_ours")

# 0 radar overview for a slide: one family, small vs. large, the same 20% removed by width and by depth
from kdcore.eval.damage import accuracy  # noqa: E402

PAIR = ["Qwen/Qwen3-1.7B", "Qwen/Qwen3-8B"]
AXES = ["knowledge", "reasoning", "language", "math", "calculation", "code", "instruction"]
NAMES = ["Knowledge", "Reasoning", "Language", "Math", "Calculation", "Code", "Instruction\nfollowing"]
LINES = [("dense", "Unpruned", "#4d4d4d", 0.15), ("width_0.2", "Width −20%", "#2b8cbe", 0.25),
         ("depth_0.2", "Depth −20%", "#f03b20", 0.25)]
ang = np.linspace(0, 2 * np.pi, len(AXES), endpoint=False)
loop = np.concatenate([ang, ang[:1]])
fig, axs = plt.subplots(1, 2, figsize=(16, 8.6), subplot_kw={"projection": "polar"})
for ax, m in zip(axs, PAIR):
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    dense = load_items(run_path(m, "dense"))
    keeps = {}
    for t, lab, col, alpha in LINES:
        items = load_items(run_path(m, t))
        acc = accuracy(items)
        vals = [acc[c] for c in AXES]
        vals += vals[:1]
        ax.plot(loop, vals, color=col, lw=3, label=lab, zorder=3)
        ax.fill(loop, vals, color=col, alpha=alpha, zorder=2)
        keeps[t] = mean(kept(dense, items))
    ax.set_thetalim(0, 2 * np.pi)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0], ["", "50%", "", "100%"], fontsize=11, color="#999999")
    ax.set_rlabel_position(360 / len(AXES) / 2)
    ax.set_xticks(ang, NAMES, fontsize=15)
    ax.tick_params(axis="x", pad=16)
    ax.grid(color="#dddddd", lw=1)
    ax.spines["polar"].set_visible(False)
    ax.set_title(m.split("/")[1], fontsize=24, fontweight="bold", pad=42)
    ax.text(0.5, -0.16, f"keeps {keeps['width_0.2']:.0%} (width)  ·  {keeps['depth_0.2']:.0%} (depth)",
            transform=ax.transAxes, ha="center", fontsize=16, color="#333333")
handles, labels = axs[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=16, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.suptitle("Remove 20%: the 8B keeps its shape, the 1.7B caves in", fontsize=26, fontweight="bold", y=1.0)
fig.text(0.5, 0.945, "Accuracy per capability on our 1,000-question suite. \"Keeps\" = share of the unpruned "
         "model's correct answers that are still correct.", ha="center", fontsize=13, color="#666666")
fig.subplots_adjust(wspace=0.5)
save(fig, "0_overview_radar")

# 7b minimal version of figure 7 for a slide: short labels, no parent lines, small legend
fig, ax = plt.subplots(figsize=(12, 6.8))
ax.set_xlim(0, 1.0)
ax.set_ylim(0.5, 1.0)
ax.add_patch(matplotlib.patches.Polygon([(0, 1.0), (0, 0.6), (0.5, 1.0)], closed=True, color="#31a354", alpha=0.08,
                                        zorder=0))
ax.annotate("better", xy=(0.07, 0.72), xytext=(0.26, 0.57), fontsize=18, fontweight="bold", color="#31a354",
            ha="center", va="center",
            arrowprops=dict(arrowstyle="-|>", color="#31a354", lw=3, mutation_scale=26, shrinkA=18))
for line in Path("results/damage_map/references.md").read_text(encoding="utf-8").splitlines():
    cells = [c.strip() for c in line.strip("|").split("|")]
    if len(cells) > 5 and re.fullmatch(r"\d+%", cells[3]):
        size, k = int(cells[3][:-1]) / 100, float(cells[4])
        nvidia = "Minitron" in cells[0]
        lab = cells[0].replace("Llama-3.1-", "").replace("-Base", "").replace("-Instruct-2512-BF16", "")
        lab = lab.replace("Minitron-4B-", "Minitron ").replace("Ministral-3-", "Ministral ")
        ax.scatter(size, k, s=520, color="#76b900" if nvidia else "#fa520f", marker="*", edgecolor="white",
                   lw=1.2, zorder=4)
        ax.annotate(lab, (size, k), textcoords="offset points", xytext=(-16, 0) if nvidia else (16, 0),
                    ha="right" if nvidia else "left", va="center", fontsize=15)
for m, s_ in [("mistralai/Ministral-3-8B-Instruct-2512-BF16", "width_0.2"), ("Qwen/Qwen3-8B", "width_0.3")]:
    f = Path("results/speed") / f"{m.replace('/', '__')}.json"
    if not f.exists() or not K[m, s_]:
        continue
    spd = json.loads(f.read_text(encoding="utf-8"))
    size = spd[s_]["block_params_M"] / spd["dense"]["block_params_M"]
    k0 = mean(K[m, s_])
    lab = SHORT[m].replace("Ministral-3-", "Ministral ").replace("Qwen3-", "Qwen3 ") + f" −{LABEL[s_].split()[1]}"
    ax.scatter(size, k0, s=240, color="white", edgecolor="#08519c", lw=2.5, zorder=4)
    if (m, s_) in runs:
        by_b = runs[m, s_]
        k1 = mean(kept(load_items(run_path(m, "dense")), by_b[max(by_b)]))
        ax.annotate("", (size, k1), (size, k0), arrowprops=dict(arrowstyle="-|>", color="#08519c", lw=2.5,
                                                                 mutation_scale=18, shrinkA=9, shrinkB=9), zorder=3)
        ax.scatter(size, k1, s=240, color="#08519c", zorder=4)
        ax.annotate(f"{lab}\n+ recovery", (size, k1), textcoords="offset points", xytext=(-18, 0), ha="right", va="center",
                    fontsize=15, color="#08519c", fontweight="bold")
    else:
        ax.annotate(lab, (size, k0), textcoords="offset points", xytext=(0, 20), ha="center", fontsize=15,
                    color="#08519c")
ax.scatter([], [], s=320, color="#999999", marker="*", label="industrial (pruned + distilled)")
ax.scatter([], [], s=150, color="#08519c", label="ours")
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
ax.set_xlabel("size vs. parent", fontsize=16)
ax.set_ylabel("ability kept", fontsize=16)
ax.tick_params(labelsize=14, length=0)
for side in ("left", "bottom"):
    ax.spines[side].set_color("#bbbbbb")
ax.grid(color="#f0f0f0", lw=1)
ax.set_title("Industrial pruning vs. ours", fontsize=24, fontweight="bold", pad=14)
ax.legend(fontsize=13, loc="lower right", frameon=False)
save(fig, "7b_industrial_vs_ours_clean")

# 8 future plan: which larger open models one RTX 4090 (24 GB) + 126 GB RAM can still prune
fig, ax = plt.subplots(figsize=(14, 6.6))
ax.set_xscale("log")
ax.set_xlim(1.2, 110)
ROWS = ["Qwen3", "Gemma 4", "Mistral / Ministral", "MoE: prune experts", "Llama / other"]
ax.set_ylim(-0.7, len(ROWS) - 0.3)
ax.invert_yaxis()
zones = [(1.2, 10, "#e5f5e0", "fits in bf16 on the 4090\nprune + LoRA recovery (done)"),
         (10, 60, "#fff7bc", "prune layer by layer (weights in 126 GB RAM)\nevaluate in 4-bit; recovery on the cluster"),
         (60, 110, "#f0f0f0", "too large\n(> RAM)")]
for lo, hi, col, txt in zones:
    ax.axvspan(lo, hi, color=col, zorder=0)
    ax.text(np.sqrt(lo * hi), -0.62, txt, ha="center", va="top", fontsize=11.5, color="#444444")
# (row, size in B, label, status): done = pruned + damage map; eval = evaluated only; next = planned; out = too large
M = [(0, 1.7, "1.7B", "done"), (0, 8, "8B", "done"), (0, 14.8, "14B", "next"), (0, 32.8, "32B", "next"),
     (1, 2, "E2B", "done"), (1, 4, "E4B", "done"), (1, 31.3, "31B", "next"),
     (2, 3, "3B", "done"), (2, 8, "8B", "done"), (2, 13.9, "Ministral 14B", "eval_next"),
     (2, 24, "Mistral Small 24B", "eval"),
     (3, 25.8, "Gemma 4 26B-A4B", "next"), (3, 30.5, "Qwen3 30B-A3B", "next"),
     (4, 70.6, "Llama 3.1 70B", "out"), (4, 81.3, "Qwen3-Next 80B", "out")]
style = {"done": dict(s=260, color="#08519c", edgecolor="#08519c"),
         "eval": dict(s=260, color="#9ecae1", edgecolor="#08519c", linewidths=2),
         "eval_next": dict(s=260, color="white", edgecolor="#e6550d", linewidths=3),
         "next": dict(s=260, color="white", edgecolor="#e6550d", linewidths=3),
         "out": dict(s=200, color="#bdbdbd", marker="x", linewidths=3)}
for row, size, lab, st in M:
    ax.scatter(size, row + 0.15, zorder=4, marker="D" if row == 3 else style[st].get("marker", "o"),
               **{k: v for k, v in style[st].items() if k != "marker"})
    below = lab in ("Gemma 4 26B-A4B", "Llama 3.1 70B", "Mistral Small 24B")
    ax.annotate(lab, (size, row + 0.15), textcoords="offset points", xytext=(0, -16 if below else 13), ha="center",
                va="top" if below else "baseline", fontsize=11.5,
                color="#e6550d" if "next" in st else "#333333", fontweight="bold" if "next" in st else None)
# the headline experiment: our pruning of Mistral Small 24B vs. Mistral's own Ministral 14B / 8B
ax.annotate("", xy=(14.3, 2.15), xytext=(23, 2.15),
            arrowprops=dict(arrowstyle="-|>", color="#e6550d", lw=2.5, ls="--", mutation_scale=20, shrinkA=12, shrinkB=12))
ax.text(18.2, 1.78, "prune it ourselves → beat Ministral 14B?", ha="center", fontsize=11.5, color="#e6550d",
        style="italic")
ax.set_yticks(range(len(ROWS)), ROWS, fontsize=14)
ax.set_xticks([2, 4, 8, 16, 32, 64], ["2B", "4B", "8B", "16B", "32B", "64B"], fontsize=13)
ax.set_xlabel("parameters (log scale)", fontsize=14)
ax.tick_params(length=0)
for side in ("left", "bottom"):
    ax.spines[side].set_visible(False)
ax.scatter([], [], s=150, color="#08519c", label="done: damage map (+ recovery)")
ax.scatter([], [], s=150, color="#9ecae1", edgecolor="#08519c", linewidths=2, label="evaluated (4-bit)")
ax.scatter([], [], s=150, color="white", edgecolor="#e6550d", linewidths=3, label="next: prune + damage map")
ax.legend(fontsize=12, loc="lower left", frameon=True, framealpha=0.95, ncol=3, bbox_to_anchor=(0, -0.25))
save(fig, "8_future_plan")


# 9 recovery pipeline diagram: one row, icons for teacher / data / student / recovered model
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

fig, ax = plt.subplots(figsize=(17, 6.2))
ax.set_xlim(0, 17)
ax.set_ylim(0, 6.2)
ax.axis("off")
BLUE, ORANGE, GREEN, GREY = "#2171b5", "#f16913", "#31a354", "#9e9e9e"


def card(x, w, color):
    ax.add_patch(FancyBboxPatch((x, 0.9), w, 3.3, boxstyle="round,pad=0.02,rounding_size=0.2", facecolor=color,
                                edgecolor="none", zorder=1))


def stack(cx, width, color, lora=False, cut=None):
    """A model as 6 layers; `width` < 1 = pruned channels; `cut` = removed layers (none here)."""
    for i in range(6):
        y = 2.45 + i * 0.22
        ax.add_patch(Rectangle((cx - 0.7 * width, y), 1.4 * width, 0.15, color=color, zorder=3))
        if width < 1:
            ax.add_patch(Rectangle((cx - 0.7, y), 1.4, 0.15, fill=False, edgecolor="#cccccc", lw=1, ls=":", zorder=2))
        if lora:
            ax.add_patch(Rectangle((cx + 0.7 * width + 0.05, y), 0.14, 0.15, color=ORANGE, zorder=3))


def doc(cx, color):
    ax.add_patch(FancyBboxPatch((cx - 0.55, 2.4), 1.1, 1.35, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor="white", edgecolor=color, lw=2, zorder=3))
    for i, w in enumerate([0.8, 0.65, 0.8, 0.5]):
        ax.add_patch(Rectangle((cx - 0.4, 3.45 - i * 0.27), w, 0.08, color=color, zorder=4))


def title(cx, t, sub):
    ax.text(cx, 2.15, t, ha="center", va="top", fontsize=15, fontweight="bold", zorder=4)
    ax.text(cx, 1.68, sub, ha="center", va="top", fontsize=11.5, color="#444444", zorder=4, linespacing=1.4)


def arrow(x0, x1, y=3.0, color="#666666", label=""):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=24, lw=2.6, color=color, zorder=2))
    if label:
        ax.text((x0 + x1) / 2, y + 0.15, label, ha="center", va="bottom", fontsize=10.5, color=color)


xs = [1.7, 5.1, 8.5, 11.9, 15.3]
for x, col in zip(xs, ["#eaf2fb", "#eaf2fb", "#fff1e6", "#fff1e6", "#e9f6ec"]):
    card(x - 1.45, 2.9, col)
stack(xs[0], 1.0, BLUE)
title(xs[0], "Teacher", "the unpruned model\nanswers 7,000 prompts once")
doc(xs[1], BLUE)
title(xs[1], "Teacher answers", "answer + top-20 token\nprobabilities, stored")
doc(xs[2], ORANGE)
title(xs[2], "Pick data", "1k–4k examples,\nmore for damaged skills")
stack(xs[3], 0.7, GREY, lora=True)
title(xs[3], "Pruned student", "frozen + small LoRA\nlearns to copy the teacher")
stack(xs[4], 0.7, GREEN)
title(xs[4], "Recovered model", "LoRA merged (same size)\nre-tested on 1,000 questions")
for a, b in zip(xs, xs[1:]):
    arrow(a + 1.5, b - 1.5)
# damage map feeds the data choice
ax.add_patch(FancyBboxPatch((xs[2] - 1.1, 5.0), 2.2, 0.75, boxstyle="round,pad=0.02,rounding_size=0.15",
                            facecolor=ORANGE, edgecolor="none", zorder=3))
ax.text(xs[2], 5.375, "Damage map", ha="center", va="center", fontsize=14, fontweight="bold", color="white", zorder=4)
ax.add_patch(FancyArrowPatch((xs[2], 5.0), (xs[2], 4.25), arrowstyle="-|>", mutation_scale=22, lw=2.4, color=ORANGE,
                             zorder=2))
ax.text(xs[2] + 1.25, 5.375, "which skills broke most", ha="left", va="center", fontsize=11.5, color=ORANGE)
# stages
ax.annotate("", (0.25, 4.55), (6.55, 4.55), arrowprops=dict(arrowstyle="-", color=BLUE, lw=2))
ax.text(3.4, 4.65, "once per model, offline", ha="center", fontsize=12, color=BLUE, fontweight="bold")
ax.annotate("", (7.05, 4.55), (16.75, 4.55), arrowprops=dict(arrowstyle="-", color=ORANGE, lw=2))
ax.text(13.6, 4.65, "every recovery run (minutes on one GPU)", ha="center", fontsize=12, color=ORANGE,
        fontweight="bold")
ax.text(8.5, 0.35, "Teacher and student never share the GPU: the teacher runs once, its stored answers are reused by "
        "every run.", ha="center", fontsize=12, color="#666666", style="italic")
save(fig, "9_recovery_pipeline")

# 9b classic distillation layout: prompt -> teacher (top) and pruned student (bottom) -> loss
fig, ax = plt.subplots(figsize=(16, 7))
ax.set_xlim(0, 16)
ax.set_ylim(0, 7)
ax.axis("off")


def rbox(x, y, w, h, fc, ec="none", lw=0, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.2", facecolor=fc,
                                edgecolor=ec, lw=lw, zorder=z))


def harrow(x0, y0, x1, y1, color="#666666", ls="-", text="", tx=None, ty=None, rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=22, lw=2.4, color=color,
                                 ls=ls, connectionstyle=f"arc3,rad={rad}", zorder=2))
    if text:
        ax.text(tx if tx is not None else (x0 + x1) / 2, ty if ty is not None else (y0 + y1) / 2 + 0.18, text,
                ha="center", va="bottom", fontsize=11.5, color=color)


# damage map -> prompts
rbox(0.3, 5.6, 2.6, 0.9, ORANGE)
ax.text(1.6, 6.05, "Damage map", ha="center", va="center", fontsize=14, fontweight="bold", color="white", zorder=3)
rbox(0.3, 2.2, 2.6, 2.7, "#fff1e6")
ax.add_patch(FancyBboxPatch((1.05, 3.35), 1.1, 1.25, boxstyle="round,pad=0.02,rounding_size=0.08",
                            facecolor="white", edgecolor=ORANGE, lw=2, zorder=3))
for i, w in enumerate([0.8, 0.65, 0.8, 0.5]):
    ax.add_patch(Rectangle((1.2, 4.3 - i * 0.25), w, 0.08, color=ORANGE, zorder=4))
ax.text(1.6, 2.75, "Prompts\n(1k–4k, by damage)", ha="center", va="center", fontsize=12.5, fontweight="bold", zorder=4)
harrow(1.6, 5.6, 1.6, 4.85, color=ORANGE)
# teacher lane
rbox(4.3, 4.3, 3.6, 2.3, "#eaf2fb")
for i in range(6):
    ax.add_patch(Rectangle((6.1 - 0.7, 5.0 + i * 0.22), 1.4, 0.15, color=BLUE, zorder=3))
ax.text(6.1, 4.55, "Teacher (unpruned)", ha="center", fontsize=14, fontweight="bold", zorder=4)
# student lane
rbox(4.3, 0.6, 3.6, 2.3, "#fff1e6")
for i in range(6):
    y = 1.25 + i * 0.22
    ax.add_patch(Rectangle((6.1 - 0.49, y), 0.98, 0.15, color=GREY, zorder=3))
    ax.add_patch(Rectangle((6.1 - 0.7, y), 1.4, 0.15, fill=False, edgecolor="#cccccc", lw=1, ls=":", zorder=2))
    ax.add_patch(Rectangle((6.1 + 0.54, y), 0.14, 0.15, color=ORANGE, zorder=3))
ax.text(6.1, 0.85, "Pruned student + LoRA", ha="center", fontsize=14, fontweight="bold", zorder=4)
# prompt -> both
harrow(2.9, 3.9, 4.3, 5.4)
harrow(2.9, 3.5, 4.3, 1.9)
# outputs
rbox(9.2, 4.6, 3.0, 1.7, "white", ec=BLUE, lw=2)
ax.text(10.7, 5.95, "Teacher answer", ha="center", fontsize=13, fontweight="bold", color=BLUE, zorder=3)
ax.text(10.7, 5.2, "\"The answer is 81.\"\n+ top-20 probabilities", ha="center", va="center", fontsize=11.5, zorder=3)
rbox(9.2, 0.9, 3.0, 1.7, "white", ec=ORANGE, lw=2)
ax.text(10.7, 2.25, "Student answer", ha="center", fontsize=13, fontweight="bold", color=ORANGE, zorder=3)
ax.text(10.7, 1.5, "its own probabilities\nfor the same tokens", ha="center", va="center", fontsize=11.5, zorder=3)
harrow(7.9, 5.45, 9.2, 5.45, color=BLUE)
ax.text(8.55, 5.65, "once, offline", ha="center", fontsize=11, color=BLUE)
harrow(7.9, 1.75, 9.2, 1.75, color=ORANGE)
# loss
rbox(13.2, 2.55, 2.5, 2.1, "#fde0dd")
ax.text(14.45, 4.2, "Loss", ha="center", fontsize=16, fontweight="bold", zorder=3)
ax.text(14.45, 3.3, "copy the answer\n+ match the\nprobabilities", ha="center", va="center", fontsize=11.5, zorder=3)
harrow(12.2, 5.2, 13.6, 4.65, color=BLUE)
harrow(12.2, 2.0, 13.6, 2.55, color=ORANGE)
# gradient back to LoRA only
ax.set_ylim(-0.6, 7)
harrow(14.45, 2.55, 7.0, 0.75, color="#cb181d", ls="--", rad=-0.35,
       text="update only the LoRA (orange)", tx=12.6, ty=-0.45)
save(fig, "9b_recovery_distillation")

# 9c minimal: three numbered steps
fig, ax = plt.subplots(figsize=(16, 5.2))
ax.set_xlim(0, 16)
ax.set_ylim(0, 5.2)
ax.axis("off")
steps = [(2.7, BLUE, "Teacher answers once", "the unpruned model writes\nanswers + probabilities"),
         (8.0, ORANGE, "Damage picks the data", "more examples for\nthe skills that broke most"),
         (13.3, GREEN, "Student learns", "a small LoRA on the pruned model\nlearns to copy the teacher")]
for cx, col, head, sub in steps:
    ax.add_patch(matplotlib.patches.Circle((cx, 3.55), 0.85, color=col, zorder=2))
    ax.text(cx, 3.55, str(steps.index((cx, col, head, sub)) + 1), ha="center", va="center", fontsize=40,
            fontweight="bold", color="white", zorder=3)
    ax.text(cx, 2.25, head, ha="center", va="center", fontsize=20, fontweight="bold", zorder=3)
    ax.text(cx, 1.3, sub, ha="center", va="center", fontsize=14, color="#555555", zorder=3, linespacing=1.4)
for a, b in [(2.7, 8.0), (8.0, 13.3)]:
    ax.add_patch(FancyArrowPatch((a + 1.2, 3.55), (b - 1.2, 3.55), arrowstyle="-|>", mutation_scale=30, lw=3,
                                 color="#bbbbbb", zorder=1))
ax.text(8.0, 0.25, "minutes per run on one RTX 4090  ·  teacher and student never share the GPU", ha="center",
        fontsize=13, color="#888888", style="italic")
save(fig, "9c_recovery_simple")


# 10-14 recovery results across all six models (width candidates, proportional allocation)
REC = {}  # model -> (setting, kept pruned, {budget: kept})
for (m, s_), by_b in runs.items():
    if not s_.startswith("width") or len(by_b) < 2:
        continue  # Qwen3-8B width 20% is a recipe experiment (4k only); the candidate is 30%
    dense = load_items(run_path(m, "dense"))
    REC[m] = (s_, kept(dense, load_items(run_path(m, s_))), {b: kept(dense, by_b[b]) for b in sorted(by_b)})
order = [m for m in PRUNED_MODELS if m in REC]


def frac(k0, k1):
    return (k1 - k0) / (1 - k0) if k0 < 1 else float("nan")


def short_setting(s_):
    return LABEL[s_].replace("width ", "width −")


if order:
    # 10 recovery curves
    fig, ax = plt.subplots(figsize=(11, 6))
    for m in order:
        s_, k0, kb = REC[m]
        xs = list(range(len(kb) + 1))
        ys = [mean(k0)] + [mean(kb[b]) for b in sorted(kb)]
        ax.plot(xs, ys, "o-", color=COLOR[m], lw=3, ms=9, label=f"{SHORT[m]} ({short_setting(s_)})")
    ends = sorted(((mean(REC[m][2][max(REC[m][2])]), m) for m in order), reverse=True)
    y_lab = []
    for v, m in ends:  # spread the end labels so equal values do not overlap
        y_lab.append(min(v, y_lab[-1] - 0.011) if y_lab else v)
        ax.annotate(f"{v:.2f}", (len(REC[m][2]), v), xytext=(len(REC[m][2]) + 0.08, y_lab[-1]), va="center",
                    fontsize=12, color=COLOR[m], fontweight="bold")
    ax.set_yticks(np.arange(0.55, 0.81, 0.05))
    budgets = sorted(REC[order[0]][2])
    ax.set_xticks(range(len(budgets) + 1), ["pruned"] + [f"{b // 1000}k" for b in budgets], fontsize=14)
    ax.set_xlim(-0.2, len(budgets) + 0.45)
    ax.set_xlabel("teacher answers used for recovery", fontsize=14)
    ax.set_ylabel("ability kept (mean of 7)", fontsize=14)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", color="#eeeeee")
    ax.set_title("The first 1k examples buy the most; returns shrink after that", fontsize=20, fontweight="bold")
    ax.legend(fontsize=11, loc="lower right", frameon=False)
    save(fig, "10_recovery_curves")

    # 11 before vs after (dumbbell)
    fig, ax = plt.subplots(figsize=(11, 5.8))
    for i, m in enumerate(order):
        s_, k0, kb = REC[m]
        a, b = mean(k0), mean(kb[max(kb)])
        ax.plot([a, b], [i, i], color="#cccccc", lw=6, solid_capstyle="round", zorder=1)
        ax.scatter(a, i, s=260, color="white", edgecolor=COLOR[m], lw=3, zorder=3)
        ax.scatter(b, i, s=260, color=COLOR[m], zorder=3)
        ax.text(a - 0.012, i, f"{a:.2f}", ha="right", va="center", fontsize=12, color="#666666")
        ax.text(b + 0.012, i, f"{b:.2f}  (+{frac(a, b):.0%} of the loss)", ha="left", va="center", fontsize=12,
                color=COLOR[m], fontweight="bold")
    ax.set_yticks(range(len(order)), [f"{SHORT[m]}\n{short_setting(REC[m][0])}" for m in order], fontsize=12)
    ax.invert_yaxis()
    ax.set_xlim(0.45, 1.0)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("ability kept (mean of 7):   ○ pruned    ● after recovery on 4,000 teacher answers",
                  fontsize=13)
    ax.grid(axis="x", color="#eeeeee")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Recovery lifts every model", fontsize=22, fontweight="bold")
    save(fig, "11_before_after")

    # 12 what comes back: share of the lost ability won back, per capability, at 4k
    G = np.array([[frac(REC[m][1][c], REC[m][2][max(REC[m][2])][c]) for c in CATS] for m in order])
    fig, ax = plt.subplots(figsize=(12, 5.4))
    im = ax.imshow(G, cmap="RdYlGn", vmin=-0.6, vmax=0.6, aspect="auto")
    for i in range(G.shape[0]):
        for j in range(G.shape[1]):
            ax.text(j, i, f"{G[i, j]:+.0%}", ha="center", va="center", fontsize=12, fontweight="bold")
    avg = np.nanmean(G, axis=0)
    ax.set_xticks(range(len(CATS)), [f"{c}\navg {a:+.0%}" for c, a in zip(CATS, avg)], fontsize=12)
    ax.set_yticks(range(len(order)), [SHORT[m] for m in order], fontsize=13)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.03, format=matplotlib.ticker.PercentFormatter(1.0, decimals=0),
                 label="share of the lost ability won back")
    best, worst = CATS[int(np.nanargmax(avg))], CATS[int(np.nanargmin(avg))]
    ax.set_title(f"What comes back: {best} most, {worst} least (4k teacher answers)", fontsize=19,
                 fontweight="bold")
    save(fig, "12_what_comes_back")

    # 13 the harder a skill was hit, the more comes back: one dot per model x capability
    fig, ax = plt.subplots(figsize=(10, 6))
    xs, ys = [], []
    for m in order:
        s_, k0, kb = REC[m]
        k1 = kb[max(kb)]
        for c in CATS:
            xs.append(1 - k0[c])
            ys.append(k1[c] - k0[c])
            ax.scatter(xs[-1], ys[-1], s=90, color=COLOR[m], alpha=0.85, edgecolor="white", zorder=3)
    fit = np.polyfit(xs, ys, 1)
    gx = np.linspace(0, max(xs) * 1.05, 50)
    ax.plot(gx, np.polyval(fit, gx), "--", color="#555555", lw=2,
            label=f"fit: gain = {fit[0]:.2f} × damage {fit[1]:+.2f}   (r = {np.corrcoef(xs, ys)[0, 1]:.2f})")
    ax.axhline(0, color="#999999", lw=1)
    for m in order:
        ax.scatter([], [], s=90, color=COLOR[m], label=SHORT[m])
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("damage from pruning (1 − kept)", fontsize=13)
    ax.set_ylabel("gain from recovery (4k)", fontsize=13)
    ax.grid(color="#f0f0f0")
    ax.set_title("The harder a skill was hit, the more comes back", fontsize=20, fontweight="bold")
    ax.legend(fontsize=10, loc="upper left", frameon=False)
    save(fig, "13_damage_vs_gain")

# 14 recipe experiments on Qwen3-8B (4k teacher answers)
q = "Qwen/Qwen3-8B"
qd = load_items(run_path(q, "dense"))
rec_dir = Path("results/recovery") / q.replace("/", "__")
bars = [("width −30%\npruned only", mean(kept(qd, load_items(run_path(q, "width_0.3")))), "#bdbdbd")]
for f, lab, col in [("width_0.3/proportional_4000_kd0.5", "width −30%\n1 epoch", "#9ecae1"),
                    ("width_0.3/proportional_4000_kd0.5_r64", "width −30%\nLoRA r64", "#6baed6"),
                    ("width_0.3/proportional_4000_kd0.5_ep3", "width −30%\n3 epochs", "#2171b5"),
                    ("width_0.2/proportional_4000_kd0.5", "width −20%\n1 epoch", "#31a354")]:
    path = rec_dir / f"{f}.json"
    if path.exists():
        bars.append((lab, mean(kept(qd, json.loads(path.read_text(encoding="utf-8"))["items"])), col))
if len(bars) > 1:
    fig, ax = plt.subplots(figsize=(11, 5.6))
    b = ax.bar(range(len(bars)), [v for _, v, _ in bars], color=[c for _, _, c in bars], width=0.62)
    ax.bar_label(b, labels=[f"{v:.2f}" for _, v, _ in bars], fontsize=15, fontweight="bold", padding=4)
    if bars[-1][0].startswith("width −20%"):  # a lighter cut starts higher: show where it started
        k20 = mean(kept(qd, load_items(run_path(q, "width_0.2"))))
        ax.plot([len(bars) - 1.31, len(bars) - 0.69], [k20, k20], color="white", lw=2.5, ls="--")
        ax.text(len(bars) - 1, k20 - 0.012, f"pruned only\n{k20:.2f}", ha="center", va="top", fontsize=11,
                color="white", fontweight="bold")
    ax.set_xticks(range(len(bars)), [lab for lab, _, _ in bars], fontsize=13)
    ax.set_ylim(0.6, 0.9)
    ax.axhline(0.85, color="#31a354", ls="--", lw=1.5)
    ax.text(-0.4, 0.853, "goal 85%", color="#31a354", fontsize=12, ha="left", va="bottom", fontweight="bold")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("ability kept (mean of 7)", fontsize=13)
    ax.grid(axis="y", color="#eeeeee")
    ax.set_title("Qwen3-8B, 4,000 teacher answers: prune less > train longer > bigger LoRA", fontsize=18,
                 fontweight="bold")
    save(fig, "14_recipe_experiments")


# 15 2:4 sparsity: capability kept per model (left panel of the team's 2:4 figure, without the memory panel)
FAM = {"Qwen": "#2a7de1", "gemma": "#f07033", "Ministral": "#00b386"}
rng = np.random.default_rng(0)
from kdcore.eval.damage import suite  # noqa: E402
cat_of = {it["id"]: it["category"] for it in suite()}
vals, lows, highs, cols, labs = [], [], [], [], []
for m in PRUNED_MODELS:
    dense, sparse = load_items(run_path(m, "dense")), load_items(run_path(m, "24"))
    if dense is None or sparse is None:
        continue
    ids = {c: [i for i, it in dense.items() if it["correct"] and cat_of.get(i) == c] for c in CATS}
    point = np.mean([np.mean([sparse[i]["correct"] for i in ids[c]]) for c in CATS if ids[c]])
    boots = []
    for _ in range(1000):  # resample the dense-correct items within each capability
        boots.append(np.mean([np.mean([sparse[i]["correct"] for i in rng.choice(ids[c], len(ids[c]))])
                              for c in CATS if ids[c]]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    vals.append(point)
    lows.append(point - lo)
    highs.append(hi - point)
    cols.append(next(v for k, v in FAM.items() if k in m))
    labs.append(SHORT[m].replace("-", " ").replace("Qwen3 ", "Qwen3\n").replace("Gemma 4 ", "Gemma 4\n")
                .replace("Ministral 3 ", "Ministral 3\n"))
if vals:
    fig, ax = plt.subplots(figsize=(9, 6.2))
    x = np.arange(len(vals))
    ax.bar(x, vals, color=cols, width=0.62, yerr=[lows, highs], capsize=5, error_kw=dict(ecolor="#555555", lw=1.5))
    for xi, v, h in zip(x, vals, highs):
        ax.text(xi, v + h + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=15, fontweight="bold")
    ax.axhline(1.0, color="black", ls="--", lw=1.5)
    ax.text(len(vals) - 0.6, 1.01, "unpruned = 1.0", ha="right", va="bottom", fontsize=12, color="#555555")
    ax.set_xticks(x, labs, fontsize=13, color="#555555")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("capability kept (mean of 7)", fontsize=14)
    ax.grid(axis="y", color="#e5e5e5")
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    n_low = sum(v <= 1 / 3 + 0.005 for v in vals)
    ax.set_title(f"2:4 sparsity: {n_low} of {len(vals)} models keep a third or less", fontsize=20, fontweight="bold",
                 pad=14)
    fig.text(0.5, -0.04, "2:4 is semi-structured: in every group of 4 weights, 2 are zero.  "
             "Error bars = 95% bootstrap CI over the questions.", ha="center", fontsize=10.5, color="#666666")
    save(fig, "15_2-4_capability_kept")


# 16 width vs depth: pruned and recovered (4k), per model, with the depth speed-up
pairs = []
for m in PRUNED_MODELS:
    w = REC.get(m)
    by_d = runs.get((m, "depth_0.1"))
    if not w or not by_d or 4000 not in by_d:
        continue
    dense = load_items(run_path(m, "dense"))
    d0, d1 = mean(kept(dense, load_items(run_path(m, "depth_0.1")))), mean(kept(dense, by_d[4000]))
    w0, w1 = mean(w[1]), mean(w[2][max(w[2])])
    f = Path("results/speed") / f"{m.replace('/', '__')}.json"
    up = None
    if f.exists():
        spd = json.loads(f.read_text(encoding="utf-8"))
        up = spd["depth_0.1"]["decode_tok_s"] / spd["dense"]["decode_tok_s"] - 1
    pairs.append((m, w[0], w0, w1, d0, d1, up))
if pairs:
    fig, ax = plt.subplots(figsize=(14, 6.6))
    x = np.arange(len(pairs))
    bw = 0.36
    for k, (off, col, lab) in enumerate([(-bw / 2, "#3182bd", "width"), (bw / 2, "#e6550d", "depth 10%")]):
        before = [p[2] if k == 0 else p[4] for p in pairs]
        after = [p[3] if k == 0 else p[5] for p in pairs]
        ax.bar(x + off, before, bw * 0.92, color=col, alpha=0.28, edgecolor=col, lw=1.5)
        ax.bar(x + off, [a - b for a, b in zip(after, before)], bw * 0.92, bottom=before, color=col,
               label=f"{lab}: pruned (light) → + recovery on 4k (solid)")
        for xi, b, a in zip(x + off, before, after):
            ax.text(xi, a + 0.01, f"{a:.2f}", ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=col)
            ax.text(xi, b - 0.012, f"{b:.2f}", ha="center", va="top", fontsize=9.5, color=col)
    ax.set_xticks(x, [f"{SHORT[p[0]]}\nW {short_setting(p[1]).split()[-1]} / D −10%"
                      + (f"\ndepth: {p[6]:+.0%} speed" if p[6] is not None else "") for p in pairs], fontsize=11)
    ax.set_ylim(0.2, 1.0)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("ability kept (mean of 7)", fontsize=13)
    ax.grid(axis="y", color="#eeeeee")
    ax.set_axisbelow(True)
    ax.legend(fontsize=11, loc="upper left", frameon=False)
    ax.set_title("Depth looks worse right after pruning, but recovers more, and it is the only one that runs faster",
                 fontsize=16, fontweight="bold")
    save(fig, "16_width_vs_depth_recovery")
