"""Damage map: 7-axis radar charts of each model before and after pruning, plus score tables.

    python scripts/plot_damage_map.py
Reads results/eval/<model>/*.json and writes to results/damage_map/:
    <model>.png      three radars (width / depth / 2:4), dense vs. every pruning level; dotted = chance
    overview.png     all pruned models, dense vs. width 20% / depth 20% / 2:4
    skipped.md       every setting not evaluated because a lower level of its method had collapsed (one table)
    scores.md        accuracy per axis, and `kept`: of the items the dense model answers correctly, the fraction the
                     pruned model still answers correctly. Items the dense model already fails cannot show damage,
                     so `kept` measures what pruning broke, free of floor and ceiling effects.

The 7 axes are the suite's categories, the same 7 capabilities as the recovery prompt pool, so the damage per axis
maps directly to an allocation of recovery data.
"""
import json
import sys
import textwrap
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kdcore.eval.suite import load_suite  # noqa: E402
from kdcore.models import PRUNED_MODELS  # noqa: E402
from kdcore.pruning.recipe import GRID, tag  # noqa: E402

EVAL, OUT = Path("results/eval"), Path("results/damage_map")
AXES = {  # axis label -> suite category
    "Knowledge": "knowledge",                            # MMLU
    "Reasoning": "reasoning",                            # ARC-Easy + Challenge
    "Language": "language",                              # HellaSwag + Winogrande
    "Math": "math",                                      # GSM8K word problems
    "Calculation": "calculation",                        # arithmetic
    "Coding": "code",                                    # HumanEval + MBPP
    "Instruction following": "instruction",              # IFEval
}
TARGETS = {m: [t for g, t in GRID if g == m] for m in ("width", "depth")}
SHORT = {m: m.split("/")[1].replace("-Instruct-2512-BF16", "").replace("-Instruct", "").replace("-it", "")
         for m in PRUNED_MODELS}

suite = load_suite()
members = {a: [it["id"] for it in suite if it["category"] == c] for a, c in AXES.items()}
# expected accuracy of random guessing: 1 / number of options for multiple choice, 0 for generated answers
CHANCE = {a: float(np.mean([1 / len(it["pairs"]) if it["type"] == "mc" else 0.0 for it in suite
                            if it["category"] == c])) for a, c in AXES.items()}


def items_of(name, method, target=None):
    path = EVAL / name.replace("/", "__") / f"{tag(method, target)}.json"
    return json.loads(path.read_text(encoding="utf-8"))["items"] if path.exists() else None


def scores(name, method, target=None):
    """Accuracy per axis, or None if that run is missing."""
    items = items_of(name, method, target)
    if items is None:
        return None
    return {a: float(np.mean([items[i]["correct"] for i in ids])) for a, ids in members.items()}


def kept(name, method, target=None):
    """Per axis: of the items the dense model gets right, the fraction this run still gets right."""
    dense, items = items_of(name, "dense"), items_of(name, method, target)
    out = {}
    for a, ids in members.items():
        solved = [i for i in ids if dense[i]["correct"]]
        out[a] = float(np.mean([items[i]["correct"] for i in solved])) if solved else float("nan")
    return out


def radar(ax, series, title):
    n = len(AXES)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    for label, s, style in series:
        v = [s[a] for a in AXES]
        ax.plot(ang + ang[:1], v + v[:1], label=label, **{k: x for k, x in style.items() if k != "fill"})
        if style.get("fill"):
            ax.fill(ang + ang[:1], v + v[:1], alpha=0.12, color=style["color"])
    ax.set_xticks(ang)
    ax.plot(ang + ang[:1], [CHANCE[a] for a in AXES] + [CHANCE[next(iter(AXES))]], color="grey", lw=1, ls=":")
    ax.set_xticklabels([textwrap.fill(a, 14) for a in AXES], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["", "0.5", "", "1.0"], fontsize=6)
    ax.set_title(title, fontsize=10, pad=14)


DENSE = {"color": "black", "lw": 2, "fill": True}
LEVEL = plt.cm.autumn_r(np.linspace(0.3, 1, 3))
OUT.mkdir(parents=True, exist_ok=True)
lines = [f"# Damage map (dense vs. pruned, {len(suite)}-question suite)", "",
         "Axes: " + ", ".join(f"{a} ({len(ids)}, chance {CHANCE[a]:.2f})" for a, ids in members.items()) + ".",
         "", "Numbers are accuracy. `kept` rows: of the items the dense model answers correctly, the fraction the "
         "pruned model still answers correctly (the damage measure). Width and depth remove the given fraction of "
         "decoder-block parameters; 2:4 zeroes 50% of block weights.", ""]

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
            for t, c in zip(TARGETS[method], LEVEL):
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
    configs = [("dense", None)] + GRID
    for method, t in configs:
        s = scores(name, method, t)
        if s is None:
            continue
        label = method if t is None else f"{method} {int(t * 100)}%"
        lines.append(f"| {label} | " + " | ".join(f"{s[a]:.2f}" for a in AXES) + f" | {np.mean(list(s.values())):.3f} |")
        if method != "dense":
            k = kept(name, method, t)
            lines.append("| ↳ kept | " + " | ".join(f"{k[a]:.2f}" for a in AXES) + f" | {np.nanmean(list(k.values())):.3f} |")
    skipped = EVAL / name.replace("/", "__") / "skipped.json"
    if skipped.exists():
        lines += ["", "Not evaluated (a lower level already collapsed): " + ", ".join(
            f"{t} ({why})" for t, why in json.loads(skipped.read_text(encoding="utf-8")).items())]
    lines.append("")

# overview: one radar per model at the matched 20% level
fig, axs = plt.subplots(2, 3, figsize=(15, 10), subplot_kw={"polar": True})
for ax, name in zip(axs.flat, PRUNED_MODELS):
    series = [(lbl, s, st) for lbl, s, st in [
        ("dense", scores(name, "dense"), DENSE),
        ("width 20%", scores(name, "width", 0.2), {"color": "tab:blue", "lw": 1.5}),
        ("depth 20%", scores(name, "depth", 0.2), {"color": "tab:orange", "lw": 1.5}),
        ("2:4 (50%)", scores(name, "2:4"), {"color": "tab:red", "lw": 1.5})] if s]
    radar(ax, series, SHORT[name])
axs.flat[0].legend(loc="upper right", bbox_to_anchor=(1.4, 1.15), fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "overview.png", dpi=110)
(OUT / "scores.md").write_text("\n".join(lines), encoding="utf-8")

# all skipped settings in one place
rows = [(SHORT[name], t, why) for name in PRUNED_MODELS
        for f in [EVAL / name.replace("/", "__") / "skipped.json"] if f.exists()
        for t, why in json.loads(f.read_text(encoding="utf-8")).items()]
(OUT / "skipped.md").write_text("\n".join(
    ["# Settings not evaluated", "", "A lower level of the same method had collapsed (mean kept over the 7 "
     "capabilities < 0.3), so higher levels were skipped (`scripts/run_damage_map.py`).", "",
     "| model | setting | reason |", "|---|---|---|"] + [f"| {m} | {t} | {why} |" for m, t, why in rows]) + "\n",
    encoding="utf-8")
print(f"wrote {OUT}/")
