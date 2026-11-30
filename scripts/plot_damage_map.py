"""Damage map: 10-axis radar charts of each model before and after pruning, plus score tables.

    python scripts/plot_damage_map.py
Reads results/eval/<model>/*.json and writes to results/damage_map/:
    <model>.png      three radars (width / depth / 2:4), dense vs. every pruning level
    overview.png     all 8 models, dense vs. width 25% / depth 25% / 2:4
    scores.md        accuracy per axis, and retained fraction (pruned / dense)
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kdcore.eval.suite import load_suite  # noqa: E402
from kdcore.models import PRUNED_MODELS  # noqa: E402
from kdcore.pruning.recipe import tag  # noqa: E402

EVAL, OUT = Path("results/eval"), Path("results/damage_map")
AXES = {  # axis -> which suite items it averages
    "MMLU": lambda it: it["category"] == "knowledge",
    "ARC-Easy": lambda it: it["source"] == "arc-easy",
    "ARC-Challenge": lambda it: it["source"] == "arc-challenge",
    "HellaSwag": lambda it: it["source"] == "hellaswag",
    "Winogrande": lambda it: it["source"] == "winogrande",
    "GSM8K": lambda it: it["source"] == "gsm8k",
    "Arithmetic": lambda it: it["category"] == "calculation",
    "HumanEval": lambda it: it["source"] == "humaneval",
    "MBPP": lambda it: it["source"] == "mbpp",
    "IFEval": lambda it: it["source"] == "ifeval",
}
TARGETS = [0.15, 0.25, 0.35, 0.45]
SHORT = {m: m.split("/")[1].replace("-Instruct-2512-BF16", "").replace("-Instruct", "").replace("-it", "")
         for m in PRUNED_MODELS}

suite = load_suite()
members = {a: [it["id"] for it in suite if f(it)] for a, f in AXES.items()}


def scores(name, method, target=None):
    """Accuracy per axis, or None if that run is missing."""
    path = EVAL / name.replace("/", "__") / f"{tag(method, target)}.json"
    if not path.exists():
        return None
    items = json.loads(path.read_text(encoding="utf-8"))["items"]
    return {a: float(np.mean([items[i]["correct"] for i in ids])) for a, ids in members.items()}


def radar(ax, series, title):
    n = len(AXES)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    for label, s, style in series:
        v = [s[a] for a in AXES]
        ax.plot(ang + ang[:1], v + v[:1], label=label, **{k: x for k, x in style.items() if k != "fill"})
        if style.get("fill"):
            ax.fill(ang + ang[:1], v + v[:1], alpha=0.12, color=style["color"])
    ax.set_xticks(ang)
    ax.set_xticklabels(list(AXES), fontsize=7)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["", "0.5", "", "1.0"], fontsize=6)
    ax.set_title(title, fontsize=10, pad=14)


DENSE = {"color": "black", "lw": 2, "fill": True}
LEVEL = plt.cm.autumn_r(np.linspace(0.25, 1, len(TARGETS)))
OUT.mkdir(parents=True, exist_ok=True)
lines = ["# Damage map (dense vs. pruned, 680-question suite)", "",
         "Axes: " + ", ".join(f"{a} ({len(ids)})" for a, ids in members.items()) + ". Numbers are accuracy; "
         "`ret` rows are pruned / dense. Width and depth remove the given fraction of decoder-block parameters; "
         "2:4 zeroes 50% of block weights.", ""]

for name in PRUNED_MODELS:
    dense = scores(name, "dense")
    if dense is None:
        continue
    fig, axs = plt.subplots(1, 3, figsize=(15, 5), subplot_kw={"polar": True})
    for ax, method in zip(axs, ["width", "depth", "2:4"]):
        series = [("dense", dense, DENSE)]
        if method == "2:4":
            s = scores(name, "2:4")
            if s:
                series.append(("2:4 (50%)", s, {"color": "tab:red", "lw": 1.5}))
        else:
            for t, c in zip(TARGETS, LEVEL):
                s = scores(name, method, t)
                if s:
                    series.append((f"{method} {int(t * 100)}%", s, {"color": c, "lw": 1.5}))
        radar(ax, series, method)
        ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.12), fontsize=7)
    fig.suptitle(SHORT[name], fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / f"{name.replace('/', '__')}.png", dpi=130)
    plt.close(fig)

    lines += [f"## {SHORT[name]}", "", "| config | " + " | ".join(AXES) + " | mean |",
              "|---|" + "---|" * (len(AXES) + 1)]
    configs = [("dense", None)] + [(m, t) for m in ("width", "depth") for t in TARGETS] + [("2:4", None)]
    for method, t in configs:
        s = scores(name, method, t)
        if s is None:
            continue
        label = method if t is None else f"{method} {int(t * 100)}%"
        lines.append(f"| {label} | " + " | ".join(f"{s[a]:.2f}" for a in AXES) + f" | {np.mean(list(s.values())):.3f} |")
        if method != "dense":
            ret = {a: s[a] / dense[a] if dense[a] else float("nan") for a in AXES}
            lines.append(f"| ↳ ret | " + " | ".join(f"{ret[a]:.2f}" for a in AXES) + f" | {np.nanmean(list(ret.values())):.3f} |")
    lines.append("")

# overview: one radar per model at the matched 25% level
fig, axs = plt.subplots(2, 4, figsize=(20, 10), subplot_kw={"polar": True})
for ax, name in zip(axs.flat, PRUNED_MODELS):
    series = [(lbl, s, st) for lbl, s, st in [
        ("dense", scores(name, "dense"), DENSE),
        ("width 25%", scores(name, "width", 0.25), {"color": "tab:blue", "lw": 1.5}),
        ("depth 25%", scores(name, "depth", 0.25), {"color": "tab:orange", "lw": 1.5}),
        ("2:4 (50%)", scores(name, "2:4"), {"color": "tab:red", "lw": 1.5})] if s]
    radar(ax, series, SHORT[name])
axs.flat[0].legend(loc="upper right", bbox_to_anchor=(1.4, 1.15), fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "overview.png", dpi=110)
(OUT / "scores.md").write_text("\n".join(lines), encoding="utf-8")
print(f"wrote {OUT}/")
