"""Industrial prune-and-distill models against their parents, next to our pruning without recovery.

    python scripts/compare_references.py          # -> results/damage_map/references.md

kept is measured against each child's own parent, on the same suite:
    NVIDIA Minitron-4B Width / Depth   vs. Llama-3.1-8B (base)
    Ministral 3 3B / 8B                vs. Mistral Small 3.1 24B (4-bit on the 4090)
For scale, the table also lists our own pruned Ministral-3-8B settings against Ministral-3-8B. Industrial models
were retrained on billions of tokens after pruning; ours are measured right after pruning, before recovery.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kdcore.eval.damage import categories, kept, load_items, mean, run_path  # noqa: E402
from kdcore.models import QUANTIZED_4BIT  # noqa: E402

PAIRS = [
    ("nvidia/Llama-3.1-Minitron-4B-Width-Base", "meta-llama/Llama-3.1-8B", "NVIDIA, width pruning + distillation"),
    ("nvidia/Llama-3.1-Minitron-4B-Depth-Base", "meta-llama/Llama-3.1-8B", "NVIDIA, depth pruning + distillation"),
    ("mistralai/Ministral-3-8B-Instruct-2512-BF16", "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
     "Mistral, cascade pruning + distillation"),
    ("mistralai/Ministral-3-3B-Instruct-2512-BF16", "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
     "Mistral, cascade pruning + distillation"),
]
OURS = ("mistralai/Ministral-3-8B-Instruct-2512-BF16", ["width_0.2", "width_0.3", "depth_0.1", "depth_0.2", "24"])


def size(name):
    """Language-model parameters (M). 4-bit checkpoints store two weights per element in the decoder linears, so
    their block count is doubled; embeddings stay unpacked."""
    path = run_path(name, "dense")
    if not path.exists():
        return None
    sz = json.loads(path.read_text(encoding="utf-8")).get("size", {})
    lm = sz.get("lm_params_M")
    return lm + sz.get("block_params_M", 0) if name in QUANTIZED_4BIT and lm else lm


cats = categories()
lines = ["# Industrial pruning vs. ours", "", "kept: of the questions the parent answers correctly, the share the child "
         "still answers correctly. Industrial children were retrained after pruning; ours are before recovery.", "",
         "| child | parent | how it was made | size vs. parent | mean kept | " + " | ".join(cats) + " |",
         "|---|---|---|---|---|" + "---|" * len(cats)]


def row(child_label, parent_label, how, ratio, k):
    return (f"| {child_label} | {parent_label} | {how} | {ratio} | {mean(k):.2f} | "
            + " | ".join(f"{k[c]:.2f}" for c in cats) + " |")


for child, parent, how in PAIRS:
    c, pa = load_items(run_path(child, "dense")), load_items(run_path(parent, "dense"))
    if c is None or pa is None:
        lines.append(f"| {child.split('/')[1]} | {parent.split('/')[1]} | {how} | | missing results | "
                     + " | " * (len(cats) - 1) + " |")
        continue
    sc, sp = size(child), size(parent)
    ratio = f"{sc / sp:.0%}" if sc and sp else ""
    lines.append(row(child.split("/")[1], parent.split("/")[1], how, ratio, kept(pa, c)))
name, settings = OURS
dense = load_items(run_path(name, "dense"))
for s in settings:
    items = load_items(run_path(name, s))
    if dense is not None and items is not None:
        lines.append(row(f"ours: {s}", name.split("/")[1], "our pruning, no recovery yet", "", kept(dense, items)))
out = Path("results/damage_map/references.md")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
