"""Pick the two pruned settings per model that recovery will work on, from the damage map.

    python scripts/pick_candidates.py                       # -> results/damage_map/candidates.{json,md}, tradeoff.png
    python scripts/pick_candidates.py --keep 0.6 --min_keep 0.3

accuracy-first  among width and depth settings (they really shrink the model; 2:4 zeros still take memory), the
                most compressed one whose mean kept (over the 7 capabilities) is at least --keep; if none reaches it,
                the one with the highest mean kept.
speed-first     among depth and 2:4 settings (the ones that run faster), the one with the highest mean kept, if it
                is at least --min_keep (not collapsed). Otherwise none, recorded with the reason.

Pruning a setting takes minutes and recovering it hours, so only these two are recovered (proposal 2.5).
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kdcore.eval.damage import kept, load_items, mean, run_path  # noqa: E402
from kdcore.models import PRUNED_MODELS  # noqa: E402
from kdcore.pruning.recipe import GRID, tag  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--keep", type=float, default=0.6, help="accuracy-first: minimum mean kept")
p.add_argument("--min_keep", type=float, default=0.3, help="speed-first: below this a setting counts as collapsed")
p.add_argument("--out_dir", default="results/damage_map")
args = p.parse_args()

REMOVED = {("2:4", None): 0.5}  # fraction of block weights zeroed; width/depth use their target
SHORT = {m: m.split("/")[1].replace("-Instruct-2512-BF16", "").replace("-it", "") for m in PRUNED_MODELS}


def label(method, target):
    return f"{method} {int(target * 100)}%" if target else "2:4 (50%)"


rows, out = {}, {}
for name in PRUNED_MODELS:
    dense = load_items(run_path(name, "dense"))
    if dense is None:
        continue
    settings = []
    for method, target in GRID:
        items = load_items(run_path(name, tag(method, target)))
        if items is None:
            continue
        k = kept(dense, items)
        pr = Path("results/pruning") / name.replace("/", "__") / f"{tag(method, target)}.json"
        stats = json.loads(pr.read_text()) if pr.exists() else {}
        settings.append({"method": method, "target": target, "tag": tag(method, target),
                         "removed": REMOVED.get((method, target), target), "mean_kept": round(mean(k), 3),
                         "kept": {c: round(v, 3) for c, v in k.items()},
                         "block_params_M": stats.get("block_params_M"), "decode_tok_s": stats.get("decode_tok_s")})
    if not settings:
        continue
    shrink = [s for s in settings if s["method"] in ("width", "depth")]
    ok = [s for s in shrink if s["mean_kept"] >= args.keep]
    acc = (max(ok, key=lambda s: (s["removed"], s["mean_kept"])) if ok
           else max(shrink, key=lambda s: s["mean_kept"]))
    acc_note = "" if ok else f"no setting keeps {args.keep:.0%}; best available"
    fast = [s for s in settings if s["method"] in ("depth", "2:4") and s["mean_kept"] >= args.min_keep
            and s["tag"] != acc["tag"]]
    spd = max(fast, key=lambda s: s["mean_kept"]) if fast else None
    out[name] = {"accuracy_first": {**acc, "note": acc_note},
                 "speed_first": spd or {"note": f"every depth / 2:4 setting below {args.min_keep} mean kept"},
                 "settings": settings}
    rows[name] = (acc, acc_note, spd)

Path(args.out_dir).mkdir(parents=True, exist_ok=True)
(Path(args.out_dir) / "candidates.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

lines = ["# Recovery candidates", "",
         f"Accuracy-first: the most compressed width or depth setting with mean kept >= {args.keep}. Speed-first: the best depth or "
         f"2:4 setting with mean kept >= {args.min_keep}. Mean kept = average over the 7 capabilities of the share "
         "of the dense model's correct answers that the pruned model still gets right.", "",
         "| model | accuracy-first | mean kept | speed-first | mean kept |", "|---|---|---|---|---|"]
for name, (acc, note, spd) in rows.items():
    lines.append(f"| {SHORT[name]} | {label(acc['method'], acc['target'])}{' (' + note + ')' if note else ''} | "
                 f"{acc['mean_kept']:.2f} | {label(spd['method'], spd['target']) if spd else 'none'} | "
                 f"{spd['mean_kept']:.2f} |" if spd else
                 f"| {SHORT[name]} | {label(acc['method'], acc['target'])}{' (' + note + ')' if note else ''} | "
                 f"{acc['mean_kept']:.2f} | none (all collapsed) | - |")
(Path(args.out_dir) / "candidates.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

# trade-off: fraction removed vs. mean kept, one panel per model, candidates circled
n = len(out)
fig, axs = plt.subplots(1, n, figsize=(3.2 * n, 3.2), squeeze=False, sharey=True)
colors = {"width": "tab:blue", "depth": "tab:orange", "2:4": "tab:red"}
for ax, (name, d) in zip(axs[0], out.items()):
    for method in ("width", "depth", "2:4"):
        pts = sorted((s["removed"], s["mean_kept"]) for s in d["settings"] if s["method"] == method)
        if pts:
            ax.plot(*zip(*pts), "o-", color=colors[method], label=method, ms=4)
    for key, marker in (("accuracy_first", "s"), ("speed_first", "D")):
        s = d[key]
        if "removed" in s:
            ax.plot(s["removed"], s["mean_kept"], marker, ms=12, mfc="none", mec="black", mew=1.5)
    ax.axhline(args.min_keep, color="grey", ls=":", lw=1)
    ax.set_title(SHORT[name], fontsize=9)
    ax.set_xlabel("fraction removed", fontsize=8)
    ax.set_ylim(0, 1)
axs[0][0].set_ylabel("mean kept", fontsize=8)
axs[0][0].legend(fontsize=7)
fig.tight_layout()
fig.savefig(Path(args.out_dir) / "tradeoff.png", dpi=120)
print((Path(args.out_dir) / "candidates.md").read_text(encoding="utf-8"))
