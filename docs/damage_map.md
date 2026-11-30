# Damage map: pruning and evaluation

What pruning breaks, per capability. Code: `kdcore/pruning/`, `kdcore/eval/`, `scripts/prune_all.py`,
`scripts/run_damage_map.py`, `scripts/plot_damage_map.py`.

## Pipeline

```
prune_all.py        6 models x 7 settings -> recipes (checkpoints/pruned/, local) + size, perplexity, latency
                    (results/pruning/<model>/<setting>.json)
run_damage_map.py   per model: dense, then every recipe re-applied -> the 1,000-question suite
                    (results/eval/<model>/<setting>.json, one process per run)
plot_damage_map.py  7-axis radars + score tables (results/damage_map/)
```

## Pruning settings (`GRID` in `kdcore/pruning/recipe.py`)

Levels are the fraction of decoder-block parameters removed (embeddings, LM head and vision towers excluded).

| Method | Levels | What is removed | How it is chosen |
|---|---|---|---|
| width | 20 / 30 / 40% | MLP channels in every layer | Wanda-sp score ‖W_down[:, c]‖·‖h_c‖; FLAP bias compensation |
| depth | 10 / 20 / 30% | whole decoder layers | greedy: remove the layer whose absence raises the calibration loss least, repeat |
| 2:4 | 50% | 2 of every 4 consecutive weights | Wanda score abs(W)·‖X‖; runs on sparse tensor cores |

Width and depth meet at 20% and 30%. Width goes further because it degrades slowly; depth starts lower because
it collapses early.

**Calibration: chat format.** 64 chunks of 512 tokens built from recovery-pool prompts (train splits, all 7
capabilities) answered by the dense model in its own chat template (`get_calibration(model, tok, "chat")`, cached in
`checkpoints/calib/`). With plain C4 text, the channels that carry chat turns and answer formats look unimportant
and are removed first: on Qwen3-1.7B at 20% width, C4 calibration keeps 4% of the GSM8K problems the dense model
solves and chat calibration 66% (full table in `proposal.md` §4). C4-calibrated runs are the ablation:
`results/pruning_c4/`, `results/eval_c4/`, `checkpoints/pruned_c4/`, and `results/ablations/`.
`scripts/calib_ablation.py` reruns the comparison for any model. Depth never removes the first or last layer, or
Gemma 4's KV "store" layers.

Why these choices: one-shot Block Influence (the first version) ignores how removed layers interact. On
Qwen3-1.7B at 20% it gives WikiText-2 perplexity 107 against 24 for the greedy loss criterion, and it collapses
Gemma 4. FLAP's bias compensation lowers width-pruned perplexity from 25.8 to 23.6 at no inference cost.
Old results of the first version are in `results/pruning_v1/`.

A pruned model is saved as a recipe (kept channels + bias / removed layers / bit-packed masks), not as weights;
`apply_recipe` reproduces it exactly from the dense checkpoint.

## The evaluation suite (`data/eval_suite.jsonl`, `kdcore/eval/suite.py`)

1,000 fixed questions, each labeled easy / medium / hard. The 7 categories are the 7 capabilities of the recovery
pool, so damage per capability maps directly to an allocation of recovery data.

| Capability | n | Source | Difficulty | Scored by |
|---|---|---|---|---|
| Knowledge | 210 | MMLU | subject level | log-likelihood of A/B/C/D |
| Reasoning | 160 | ARC-Easy 60, ARC-Challenge 100 | dataset | log-likelihood |
| Language | 200 | HellaSwag 100, Winogrande 100 | how many dense models solve it | log-likelihood |
| Math | 100 | GSM8K | solution steps | greedy answer, number after `####` |
| Calculation | 150 | arithmetic, generated hard tier | digits / operations | greedy answer, last number |
| Code | 100 | HumanEval 50, MBPP 50 | solution length | generated code run against unit tests |
| Instruction | 80 | IFEval | number of instructions | IFEval strict checker |

- Instruct models answer through their chat template (Qwen3 in non-thinking mode); base models (references) get
  few-shot worked examples (`fewshot.py`).
- The hard calculation tier (3×2- and 3×3-digit products, a·b + c) is solved about half the time by the dense
  models, so it has room to fall. The first suite's 4×3-digit products and (a + b)·c − d were solved 5% and 0%.
- Multiple choice (570 items) is cheap; generation (430 items) dominates evaluation time.
- The first 680-question suite is `data/eval_suite_v1.jsonl`; its results are in `results/eval_v1/`. Do not mix
  the two.

## Collapse rule

Levels of a method are evaluated from low to high. Once a level has collapsed (mean `kept` over the 7 capabilities
below 0.3), the higher levels of that method are skipped. Each model's skips are in `results/eval/<model>/skipped.json`, and all of them in one table in `results/damage_map/skipped.md`: a
collapsed model pruned further says nothing new. Example: Qwen3-1.7B at 20% width drops MMLU and ARC to chance and
math, calculation and code to about 0.

## Damage measure

- **kept** (main measure): of the items the dense model answers correctly, the fraction the pruned model still
  answers correctly. Items the dense model already fails cannot show damage, so this has no floor or ceiling
  effect. Capability damage = 1 − kept.
- **Accuracy**, with multiple choice read against chance (0.25; 0.5 for Winogrande). The radars draw chance as a
  dotted ring.
- **Perplexity** (WikiText-2) is recorded but is not a damage measure: Qwen3-0.6B kept perplexity 36 while its
  suite score fell from 0.54 to 0.16, and Gemma 4's instruction-tuned checkpoints score 50–130 even when dense.
- **Latency and memory** come from `prune_all.py` (prefill time, decode tokens/s, peak memory). Measure them with
  nothing else running on the GPU or CPU; remote desktop streaming roughly halved decode speed once.

## Speed of a run

Generation dominates. Two measures keep it short:

- **Batch size from free GPU memory** (`auto_batch`): the KV cache per sequence is estimated from the model config
  and batches fill the free memory, up to 64 sequences. Small models were limited to 5–8 before.
- **Stop repetition loops** (`RepetitionStop`): heavily pruned models often loop until the token limit. A sequence
  stops once its last 96 tokens repeat a block of at most 48 tokens; such an answer is wrong either way.

## Commands

```bash
python scripts/prune_all.py                 # all PRUNED_MODELS x GRID, resumable
python scripts/run_damage_map.py            # dense + every recipe, skips finished runs
python scripts/plot_damage_map.py
python scripts/run_eval.py --model Qwen/Qwen3-8B --method depth --target 0.2   # one run
```
