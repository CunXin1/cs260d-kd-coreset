"""Compare vision and text damage for one model: tables and figures from results/vision and results/eval.

    python scripts/vision_compare.py                      # Ministral 3 3B
    python scripts/vision_compare.py --model google/gemma-4-E2B-it
    python scripts/vision_compare.py --calib c4           # the C4-calibrated ablation (results/*_c4/)

Writes into results/vision/<model>/:
  summary.md             accuracy and retained fraction (pruned / dense) per task, next to the text suite
  retained_by_task.png   retained fraction per pruning setting: POPE, MMBench, TextVQA and the group's text suite
  text_vs_vision.png     text retained (x) against mean vision retained (y); below the diagonal = vision hurt more
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kdcore.pruning.recipe import DEFAULT_CALIB, GRID, tag  # noqa: E402

TASKS = [("pope", "POPE"), ("mmbench", "MMBench"), ("textvqa", "TextVQA")]
CHANCE = {"pope": 0.5, "mmbench": 0.25, "textvqa": 0.0}
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # categorical slots 1-4, fixed order (validated)
INK, INK2, GRIDC, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
METHOD_STYLE = {"width": (SERIES[0], "o"), "depth": (SERIES[1], "s"), "2:4": (SERIES[2], "^")}

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
                     "font.size": 11, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlecolor": INK, "axes.titlesize": 12, "axes.titleweight": "bold"})


def label(method, target):
    return "2:4" if method == "2:4" else f"{method} {int(round(target * 100))}%"


def load(folder, cfg):
    p = folder / f"{cfg}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRIDC, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mistralai/Ministral-3-3B-Instruct-2512-BF16")
    p.add_argument("--calib", default=DEFAULT_CALIB, choices=["chat", "c4"])
    args = p.parse_args()
    slug, sfx = args.model.replace("/", "__"), ("" if args.calib == DEFAULT_CALIB else f"_{args.calib}")
    vdir, tdir = ROOT / "results" / f"vision{sfx}" / slug, ROOT / "results" / f"eval{sfx}" / slug

    dense = load(vdir, "dense")
    if dense is None:
        sys.exit(f"no dense result in {vdir}; run vision_eval.py first")
    tdense = load(tdir, "dense")
    tasks = [(k, n) for k, n in TASKS if k in dense["scores"] and dense["scores"][k]["acc"] > 0]
    skipped = [n for k, n in TASKS if k in dense["scores"] and dense["scores"][k]["acc"] == 0]
    if skipped:
        print(f"skipping {skipped}: the dense model scores 0, so a retained fraction is undefined")

    rows = []
    for method, target in GRID:
        cfg = tag(method, target)
        v = load(vdir, cfg)
        if v is None:
            continue
        t = load(tdir, cfg)
        r = {"cfg": cfg, "method": method, "label": label(method, target), "v": v,
             "ret": {k: v["scores"][k]["acc"] / dense["scores"][k]["acc"] for k, _ in tasks
                     if dense["scores"][k]["acc"] > 0}}
        r["vision_ret"] = sum(r["ret"].values()) / len(r["ret"])
        if t and tdense:
            r["text_acc"] = t["summary"]["overall"]["all"]["acc"]
            r["text_ret"] = r["text_acc"] / tdense["summary"]["overall"]["all"]["acc"]
        rows.append(r)
    if not rows:
        sys.exit("no pruned results yet")

    # ---- table
    head = "| setting | block params (M) | WikiText ppl | " + " | ".join(n for _, n in tasks) + \
           " | vision retained (mean) | text suite |"
    lines = [f"**{args.model}**: accuracy, with the retained fraction of the dense score in parentheses.", "",
             head, "|" + "---|" * (head.count("|") - 1)]
    tline = f"{tdense['summary']['overall']['all']['acc']:.3f}" if tdense else "n/a"
    lines.append(f"| dense | {dense['block_params_M']} | {dense.get('ppl_wikitext', 'n/a')} | " +
                 " | ".join(f"{dense['scores'][k]['acc']:.3f}" for k, _ in tasks) + f" | 100% | {tline} |")
    for r in rows:
        v = r["v"]
        cells = " | ".join(f"{v['scores'][k]['acc']:.3f} ({r['ret'][k]:.0%})" for k, _ in tasks)
        text = f"{r['text_acc']:.3f} ({r['text_ret']:.0%})" if "text_ret" in r else "n/a"
        lines.append(f"| {r['label']} | {v['block_params_M']} | {v.get('ppl_wikitext', 'n/a')} | {cells} | "
                     f"{r['vision_ret']:.0%} | {text} |")
    lines += ["", f"{dense['n_per_task']} questions per task, {dense['dtype']}, images up to "
                  f"{dense['max_image_size']} px. Chance level: POPE 50%, MMBench 25% (2-4 options), TextVQA 0%. "
                  "Retained fractions are not chance-corrected, as in the text damage map; a POPE score near 0.5 "
                  "means the model no longer looks at the image.",
              "", "Answers in the expected format (share of questions whose top next token is an answer option):", ""]
    for r in [{"label": "dense", "v": dense}] + rows:
        lines.append(f"- {r['label']}: " + ", ".join(f"{n} {r['v']['scores'][k]['format_ok']:.0%}"
                                                     for k, n in tasks if k != "textvqa"))
    (vdir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- figure 1: retained fraction per task
    color = {"pope": SERIES[0], "mmbench": SERIES[1], "textvqa": SERIES[2], "text": SERIES[3]}  # fixed per entity
    series = [(n, color[k], [r["ret"][k] * 100 for r in rows]) for k, n in tasks]
    if all("text_ret" in r for r in rows):
        series.append((f"text suite ({tdense['summary']['overall']['all']['n']} q.)", color["text"], [r["text_ret"] * 100 for r in rows]))
    fig, ax = plt.subplots(figsize=(max(8, 1.5 * len(rows) + 3), 4.6))
    w = 0.8 / len(series)
    for j, (name, c, vals) in enumerate(series):
        xs = [i + (j - (len(series) - 1) / 2) * w for i in range(len(rows))]
        ax.bar(xs, vals, w * 0.92, color=c, label=name)
    ax.axhline(100, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    ax.set_xticks(range(len(rows)), [r["label"] for r in rows])
    ax.set_ylabel("score retained vs. dense (%)")
    ax.set_title(f"What pruning the language model does to vision: {args.model.split('/')[-1]}", loc="left")
    ax.legend(frameon=False, ncols=len(series), loc="upper center", bbox_to_anchor=(0.5, -0.1), labelcolor=INK2)
    style(ax)
    fig.tight_layout()
    fig.savefig(vdir / "retained_by_task.png", dpi=200, facecolor="white")
    plt.close(fig)

    # ---- figure 2: text vs vision
    pts = [r for r in rows if "text_ret" in r]
    if pts:
        fig, ax = plt.subplots(figsize=(6.2, 5.6))
        vals = [r["text_ret"] * 100 for r in pts] + [r["vision_ret"] * 100 for r in pts]
        lo, hi = min(min(vals), 50) - 5, max(max(vals), 100) + 5
        ax.plot([lo, hi], [lo, hi], color=INK2, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(hi - 1, lo + 2, "below the line:\nvision hurt more than text", ha="right", va="bottom", color=INK2,
                fontsize=9)
        for method, (c, m) in METHOD_STYLE.items():
            sel = [r for r in pts if r["method"] == method]
            if sel:
                ax.scatter([r["text_ret"] * 100 for r in sel], [r["vision_ret"] * 100 for r in sel], s=70, color=c,
                           marker=m, edgecolor="white", linewidth=1.5, label=method, zorder=3)
        placed = []  # label anchors already used, to keep nearby labels apart
        for r in sorted(pts, key=lambda r: (-r["vision_ret"], r["text_ret"])):
            x, y = r["text_ret"] * 100, r["vision_ret"] * 100
            for dx, dy, ha in [(7, 4, "left"), (7, -13, "left"), (-7, 4, "right"), (-7, -13, "right")]:
                key = (x + dx / 3, y + dy / 3)
                if all(abs(key[0] - a) > 6 or abs(key[1] - b) > 2.5 for a, b in placed):
                    break
            placed.append(key)
            ax.annotate(r["label"], (x, y), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=9, color=INK)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("text suite retained (%)")
        ax.set_ylabel("vision retained, mean of 3 tasks (%)")
        ax.set_title("Does pruning hurt seeing more than text?", loc="left")
        ax.legend(frameon=False, loc="upper left", labelcolor=INK2)
        style(ax)
        ax.grid(axis="x", color=GRIDC, linewidth=0.8)
        fig.tight_layout()
        fig.savefig(vdir / "text_vs_vision.png", dpi=200, facecolor="white")
        plt.close(fig)
    print("\n".join(lines[:len(rows) + 5]))
    print(f"wrote {vdir / 'summary.md'}, retained_by_task.png" + (", text_vs_vision.png" if pts else
                                                                     " (no text results yet for the scatter)"))


if __name__ == "__main__":
    main()
