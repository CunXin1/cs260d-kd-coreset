# What Does Pruning Break, and What Brings It Back?

CS 260D (Large-Scale Machine Learning, Fall 2026) course project: damage maps and recovery laws for pruned LLMs.

Structured pruning really makes a language model smaller and faster, but quality drops sharply, and papers usually summarize the damage with one perplexity or average score. We ask:
1. **What exactly breaks?** Do knowledge, math, code and instruction following degrade at the same rate, and how does this depend on model size and family?
2. **What brings it back?** How does recovery depend on model size, pruning ratio, amount of recovery data, and which data is used?

See [proposal.md](proposal.md) for the full design, related work and plan, and [summary.md](summary.md) for the one-page version (Bruinlearn, Nov 30).

## Approach

- **Models.** Four open families, 0.6B to 8B, all with gated MLPs. For the multimodal Gemma 4 and Ministral 3 checkpoints, the text study prunes only the language model.

  | Family | Checkpoints |
  |---|---|
  | Qwen3 | 0.6B, 8B (non-thinking mode) |
  | Llama-3 | 3.2-3B, 3.1-8B (Instruct) |
  | Gemma 4 | E2B, E4B (it) |
  | Ministral 3 | 3B, 8B (Instruct-2512-BF16) |

  NVIDIA's Llama-3.1-Minitron-4B (Width / Depth) and their parent Llama-3.1-8B serve as an industrial pruned-and-distilled reference. They are only evaluated, never pruned or trained.
- **Pruning.** Three methods, all used in practice and all giving real speed-ups.
  - **Depth:** remove whole layers by Block Influence.
  - **Width:** remove MLP channels by Wanda-sp score.
  - **2:4 semi-structured:** Wanda score, run on sparse tensor cores.

  Methods are compared at matched removal of decoder-block parameters: 15 / 25 / 35 / 45% for depth and width, and the fixed 50% for 2:4.
- **Damage map.** For every capability, measure the retained fraction against the dense model, with multiple-choice scores taken above chance. Also record latency and memory.

  | Capability | Benchmark (lm-eval task) |
  |---|---|
  | Knowledge | MMLU (`mmlu`) |
  | Commonsense / reasoning | ARC-Challenge (`arc_challenge`), HellaSwag (`hellaswag`) |
  | Math | GSM8K (`gsm8k`) |
  | Code | MBPP (`mbpp`), HumanEval (`humaneval`) |
  | Instruction following | IFEval (`ifeval`) |
  | Language modeling | WikiText-2 (`wikitext`), held-out C4 (`kdcore/evaluate.py`) |

- **Recovery without an online teacher.** The dense model answers a prompt pool offline; we store the answers and the top-20 token probabilities. The pruned student is then trained with bf16 LoRA on these answers (cross-entropy, optionally plus KL to the stored top-20). Teacher and student never share the GPU, so every model fits on one RTX 4090.
- **Damage-aware data allocation.** Under a fixed budget of N prompts: uniform, damage-proportional, highest-damage, and damage-weighted coverage, F(S) = Σ_i d_i · max_{j∈S} s_ij.
- **Recovery laws.** Recovered fraction (score_rec − score_pruned) / (score_dense − score_pruned) as a function of family × size × pruning method and level × budget (1k / 4k / 16k) × allocation rule.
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
- [x] Environment (Windows 11, RTX 4090, CUDA) and model downloads for the 8 v2 checkpoints and 3 references
- [x] Pruning for the gated-MLP models (`kdcore/pruning/`: depth, width, 2:4), smoke-tested
- [x] Evaluation suite: 680 fixed questions, 7 categories, easy / medium / hard (`data/eval_suite.jsonl`)
- [ ] Damage map (dense baselines running; four small models first, then the 8B-class models and the references)
- [ ] Offline teacher answers + top-20 probabilities; bf16 LoRA recovery grid
- [ ] Vision extension
- [ ] Recovery curves and final report (Dec 11)

## Layout

```
kdcore/
  models.py      PRUNED_MODELS (8) and REFERENCE_MODELS (3, evaluation only)
  pruning/       v2 pruning for Qwen3 / Llama-3 / Gemma 4 / Ministral 3; prune(model, method, calib, target=...)
  eval/          suite.py (build/load the 680-question suite), runner.py (scoring), codeexec.py (run code tests)
    arch.py        load models; locate the language model, decoder layers and MLP projections
    calibration.py calibration data (C4, GSM8K, MBPP, WikiText) for pruning scores
    width.py       remove MLP channels (Wanda-sp score), physically shrinking the model
    depth.py       remove whole decoder layers (Block Influence)
    semistructured.py  2:4 sparsity (Wanda score)
    stats.py       parameter counts and latency
  data.py        C4 pool / calibration / held-out splits, WikiText-2
  evaluate.py    perplexity
  select.py      random, top-k, k-means, facility location (+ weights), gradient error
  features.py    pilot: KD-gradient proxy, KL and embedding features
  distill.py     pilot: online KD loop
  prune.py       pilot: OPT-only MLP-channel pruning
  sparsegpt.py   pilot: one-shot SparseGPT and magnitude pruning
scripts/
  download_models.py     download the 8 pruned + 3 reference models (~125GB)
  prune_smoke.py         dense vs. width / depth / 2:4 on each model
  build_eval_suite.py    rebuild data/eval_suite.jsonl (seeded, deterministic)
  run_eval.py            evaluate a dense or pruned model -> results/eval/<model>/<config>.json
  run_prelim.py          pilot experiment: prune -> select -> distill -> evaluate
  oneshot_calibration.py pilot: one-shot unstructured pruning baselines
results/                 pilot results (prelim.json, damage_fl.json, logs)
```

## Setup

Tested on Windows 11, RTX 4090 24GB, Python 3.12.

```bash
python -m venv .venv
.venv/Scripts/activate            # Linux / macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements.txt
huggingface-cli login             # the Llama repos are gated
```

Windows notes:
- Open text files with `encoding="utf-8"`; the default codec is GBK.
- Triton and vLLM do not run natively; the "triton not found" warning is harmless. Use HF `generate`, or WSL for vLLM.
- lm-eval's code-execution metric (HumanEval / MBPP) does not support Windows; run those two tasks in WSL.

## Run

```bash
# Download all v2 models into the HF cache, or name specific repos
python scripts/download_models.py
python scripts/download_models.py Qwen/Qwen3-0.6B

# Pruning smoke test on one model
python scripts/prune_smoke.py --models Qwen/Qwen3-0.6B --out results/prune_smoke.json

# Evaluation suite (680 questions; ~5 min for Qwen3-0.6B on a 4090)
python scripts/run_eval.py --model Qwen/Qwen3-0.6B
python scripts/run_eval.py --model Qwen/Qwen3-8B --method width --target 0.25

# Pilot: smoke test (~1 min on a 4090), and the full run
python scripts/run_prelim.py --pool 40 --budget 8 --steps 4 --wiki_segments 2 --out /tmp/tiny.json
python scripts/run_prelim.py --out results/prelim.json
```

## Team

| Member | Responsibility |
|---|---|
| _TBD_ | pruning pipeline and damage map |
| _TBD_ | offline teacher and LoRA recovery |
| _TBD_ | data allocation and selection |
| Yidian Chen | vision extension (§2.6) |
