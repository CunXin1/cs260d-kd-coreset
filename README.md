# What Does Pruning Break, and What Brings It Back?

CS 260D (Large-Scale Machine Learning, Fall 2026) course project: damage maps and recovery laws for pruned LLMs.

Structured pruning really makes a language model smaller and faster, but quality drops sharply, and papers usually summarize the damage with one perplexity or average score. We ask:
1. **What exactly breaks?** Do knowledge, math, code and instruction following degrade at the same rate, and how does this depend on model size and family?
2. **What brings it back?** How does recovery depend on model size, pruning ratio, amount of recovery data, and which data is used?

See [proposal.md](proposal.md) for the full design, related work and plan, and [summary.md](summary.md) for the one-page version (Bruinlearn, Nov 30). How the code works: [docs/damage_map.md](docs/damage_map.md) (pruning and evaluation) and [docs/recovery.md](docs/recovery.md) (offline teacher, LoRA distillation, data allocation).

## Approach

- **Models.** Three open families, a small and a large model each, 1.7B to 8B, all with gated MLPs. For the multimodal Gemma 4 and Ministral 3 checkpoints, the text study prunes only the language model.

  | Family | Checkpoints |
  |---|---|
  | Qwen3 | 1.7B, 8B (non-thinking mode) |
  | Gemma 4 | E2B, E4B (it) |
  | Ministral 3 | 3B, 8B (Instruct-2512-BF16); themselves pruned and distilled from Mistral Small 3.1 |

  Two industrial prune-and-distill references, each with its parent, are only evaluated, never pruned or trained: NVIDIA's Llama-3.1-Minitron-4B (Width / Depth) with Llama-3.1-8B, and Mistral Small 3.1 (24B, evaluated in 4-bit on the 4090), the parent of Ministral 3. Qwen3-0.6B, Llama-3.2-3B and Llama-3.1-8B-Instruct were dropped; their results stay in `results/`.
- **Pruning.** Three methods, all used in practice and all giving real speed-ups.
  - **Depth:** remove whole layers greedily, one at a time, by the smallest increase in calibration loss.
  - **Width:** remove MLP channels by Wanda-sp score, with FLAP bias compensation.
  - **2:4 semi-structured:** Wanda score, run on sparse tensor cores.

  Methods are compared at matched removal of decoder-block parameters: 20 / 30 / 40% for width, 10 / 20 / 30% for depth, and the fixed 50% for 2:4 (7 settings per model, `GRID` in `kdcore/pruning/recipe.py`).
- **Damage map.** For every capability, measure the retained fraction against the dense model on a fixed 1,000-question suite (`data/eval_suite.jsonl`), shown as 7-axis radar charts. Damage = of the questions the dense model answers correctly, the fraction the pruned model still gets right. Also record WikiText-2 perplexity, latency and memory.

  | Capability | Questions | Source |
  |---|---|---|
  | Knowledge | 210 | MMLU |
  | Reasoning | 160 | ARC-Easy (60), ARC-Challenge (100) |
  | Language | 200 | HellaSwag, Winogrande (100 each) |
  | Math | 100 | GSM8K |
  | Calculation | 150 | arithmetic, up to 3×3-digit multiplication |
  | Code | 100 | HumanEval, MBPP (executed against unit tests) |
  | Instruction following | 80 | IFEval |

- **Recovery without an online teacher.** The dense model answers a prompt pool offline; we store the answers and the top-20 token probabilities. The pruned student is then trained with bf16 LoRA on these answers (cross-entropy, optionally plus KL to the stored top-20). Teacher and student never share the GPU, so every model fits on one RTX 4090.
- **Damage-aware data allocation.** Under a fixed budget of N prompts: uniform, damage-proportional, highest-damage, and damage-weighted coverage, F(S) = Σ_i d_i · max_{j∈S} s_ij.
- **Recovery laws.** Recovered fraction (score_rec − score_pruned) / (score_dense − score_pruned). The damage map picks two candidates per model (accuracy-first and speed-first); each is recovered at budgets of 1k / 4k / 16k prompts, and the allocation rules are compared on two models.
- **Vision extension** (Yidian Chen). What pruning does to vision in Gemma 4 / Ministral 3 (POPE, TextVQA, ChartQA, DocVQA, MMBench, MMMU via lmms-eval): language model vs. vision encoder vs. visual-token pruning, and whether text-only recovery brings vision back.

## Pilot (done)

OPT-125M with 50% of MLP channels removed, online KD on 128 of 2,000 C4 chunks, 150 steps, equal compute for every method ([results/prelim.json](results/prelim.json), [results/damage_fl.json](results/damage_fl.json)).

| Recovery data | WikiText-2 ppl | C4 ppl |
|---|---|---|
| dense / no recovery | 27.6 / 89.8 | 26.7 / 66.0 |
| random (2 seeds) | 63.6 – 65.5 | 43.0 – 43.4 |
| highest teacher–student KL (2 seeds) | **54.0 – 54.3** | 43.6 – 43.8 |
| damage-weighted coverage (2 seeds) | 55.0 – 55.3 | 43.5 |
| CRAIG on the KD gradient, weighted | 67.4 | 48.4 |
| same subset, unweighted | 58.4 | 43.5 |
| whole pool (reference) | 51.4 | 40.8 |

Focusing on damage gets within 2.7 points of the whole pool with 6.4% of the data, but the gain shows on WikiText and not on C4: one perplexity number cannot tell what was repaired. This motivates the per-capability damage map.

## Status (2026-11-29)

- [x] Pilot on OPT-125M
- [x] v2 proposal and summary
- [x] Environment (Windows 11, RTX 4090, CUDA) and model downloads for the 6 pruned models and 4 references
- [x] Pruning for the gated-MLP models (`kdcore/pruning/`: greedy loss-based depth, width with bias compensation, 2:4)
- [x] Evaluation suite: 1,000 fixed questions, 7 categories, easy / medium / hard (`data/eval_suite.jsonl`; the first 680-question version is `data/eval_suite_v1.jsonl`, results in `results/eval_v1/`)
- [x] Recovery prompt pool: 55k train-split prompts in the same 7 capabilities (`data/recovery_pool.jsonl`)
- [ ] Damage map: 6 models x 7 settings (running), then Mistral Small 3.1
- [ ] Offline teacher answers + top-20 probabilities; bf16 LoRA recovery grid
- [ ] Vision extension
- [ ] Recovery curves and final report (Dec 11)

## Layout

```
kdcore/
  models.py      PRUNED_MODELS (6) and REFERENCE_MODELS (4, evaluation only)
  pruning/       v2 pruning for Qwen3 / Gemma 4 / Ministral 3; prune(model, method, calib, target=...)
  eval/          suite.py (build/load the 1,000-question suite), runner.py (scoring), codeexec.py (run code tests),
                 fewshot.py (worked examples for base models)
  recovery/      pool.py (recovery prompt pool from train splits), teacher.py (offline teacher answers + top-20
                 log-probs), train.py (bf16 LoRA, CE + top-k KL), allocate.py (damage-aware data allocation)
    arch.py        load models; locate the language model, decoder layers and MLP projections
    calibration.py calibration data (C4, GSM8K, MBPP, WikiText) for pruning scores
    width.py       remove MLP channels (Wanda-sp score, FLAP bias compensation), physically shrinking the model
    depth.py       remove whole decoder layers (greedy calibration loss; Block Influence as an option)
    semistructured.py  N:M sparsity, used as 2:4 (Wanda score)
    stats.py       parameter counts and latency
    recipe.py      save / re-apply pruning decisions; GRID of pruning settings
  data.py        C4 pool / calibration / held-out splits, WikiText-2
  evaluate.py    perplexity
  select.py      random, top-k, k-means, facility location (+ weights), gradient error
  features.py    pilot: KD-gradient proxy, KL and embedding features
  distill.py     pilot: online KD loop
  prune.py       pilot: OPT-only MLP-channel pruning
  sparsegpt.py   pilot: one-shot SparseGPT and magnitude pruning
scripts/
  download_models.py     download the pruned and reference models
  prune_smoke.py         dense vs. width / depth / 2:4 on each model
  prune_all.py           prune every model at every GRID setting, save recipes -> results/pruning/
  build_eval_suite.py    rebuild data/eval_suite.jsonl (seeded, deterministic)
  relabel_difficulty.py  language difficulty by how many dense models answer each item
  run_eval.py            evaluate a dense or pruned model -> results/eval/<model>/<config>.json
  run_damage_map.py      evaluate every saved recipe
  plot_damage_map.py     7-axis radars and score tables -> results/damage_map/
  build_recovery_pool.py rebuild data/recovery_pool.jsonl
  pick_candidates.py     two recovery candidates per model from the damage map + trade-off plot
  generate_teacher.py    dense model answers recovery prompts offline -> checkpoints/teacher/<model>/
  recover.py             LoRA recovery of one pruned setting, then evaluation -> results/recovery/
  run_recovery_grid.py   all candidates x budgets (+ allocation-rule comparison), resumable
  analyze_recovery.py    recovered fraction per capability, recovery curves and laws, rule comparison
  measure_speed.py       speed and memory of every setting on an idle GPU (+ 2:4 sparse kernels)
  compare_references.py  Minitron / Ministral vs. their parents, next to our pruning
  calib_ablation.py      C4 vs. chat-format calibration
  md_to_docx.py          summary.md -> summary.docx
  run_prelim.py          pilot experiment: prune -> select -> distill -> evaluate
  oneshot_calibration.py pilot: one-shot unstructured pruning baselines
results/                 pilot results (prelim.json, damage_fl.json, logs); eval/, pruning/ (pruning_v1/: first
                         pruning version, Block Influence depth and no width compensation), damage_map/
```

## Setup

Tested on Windows 11, RTX 4090 24GB, Python 3.12.

```bash
python -m venv .venv
.venv/Scripts/activate            # Linux / macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements.txt
huggingface-cli login             # the Llama reference repos are gated
```

Windows notes:
- Open text files with `encoding="utf-8"`; the default codec is GBK.
- Triton and vLLM do not run natively; the "triton not found" warning is harmless. Use HF `generate`, or WSL for vLLM.
- lm-eval's code-execution metric does not support Windows, so the suite runs code tests in its own subprocess runner.

## Run

```bash
# Download all v2 models into the HF cache, or name specific repos
python scripts/download_models.py
python scripts/download_models.py Qwen/Qwen3-1.7B

# Pruning smoke test on one model
python scripts/prune_smoke.py --models Qwen/Qwen3-1.7B --out results/prune_smoke.json

# Evaluation suite (1,000 questions)
python scripts/run_eval.py --model Qwen/Qwen3-1.7B
python scripts/run_eval.py --model Qwen/Qwen3-8B --method width --target 0.2

# Damage map: prune everything, evaluate every recipe, plot
python scripts/prune_all.py
python scripts/run_damage_map.py
python scripts/plot_damage_map.py

# Pilot: smoke test (~1 min on a 4090), and the full run
python scripts/run_prelim.py --pool 40 --budget 8 --steps 4 --wiki_segments 2 --out /tmp/tiny.json
python scripts/run_prelim.py --out results/prelim.json
```

## Team

| Member | Responsibility |
|---|---|
| Ruibo Sun | |
| Jingyu Huang | |
| Yidian Chen | vision extension (§2.6) |
