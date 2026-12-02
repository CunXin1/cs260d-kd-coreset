# CLAUDE.md

CS 260D (UCLA, Fall 2026) course project on pruning LLMs and recovering them with data.

## Project
- **v1 (done, pilot).** Results in `results/`, summarized in §4 of `proposal.md` (the v1 proposal and summary were removed; they are in git history). OPT-125M with 50% of MLP channels pruned, online KD recovery, and a comparison of data-selection methods (random, highest-KL, CRAIG-KD, damage-weighted coverage). Keep the pilot files in `results/` unchanged; they are the record of the pilot.
- **v2 (current direction).** `proposal.md`, `summary.md`. *What does pruning break, and what brings it back?*
  - **Pruning methods.** Three methods in `kdcore/pruning/`:
    - **depth:** remove whole layers greedily, one at a time, by the smallest increase in calibration loss (Shortened LLaMA). One-shot Block Influence is kept as `criterion="bi"`; it collapses Gemma 4 and is much worse elsewhere (Qwen3-1.7B, 20%: perplexity 107 vs. 24);
    - **width:** remove MLP channels by Wanda-sp score, with FLAP bias compensation (25.8 → 23.6 on Qwen3-1.7B, 20%);
    - **2:4:** semi-structured sparsity by Wanda score (`semistructured.py` supports any N:M; only 2:4 has hardware support).

    **Calibration is chat format** (`DEFAULT_CALIB = "chat"`): recovery-pool prompts answered by the dense model in its chat template, cached in `checkpoints/calib/`. C4 calibration removes what instruction tuning added (Qwen3-1.7B, 20% width: GSM8K kept 0.04 vs. 0.66 with chat); C4 runs are kept as the ablation in `results/pruning_c4/`, `results/eval_c4/`, `checkpoints/pruned_c4/`, `results/ablations/`.

    No attention-head pruning. The grid is `GRID` in `kdcore/pruning/recipe.py`: width 20 / 30 / 40%, depth 10 / 20 / 30% of decoder-block parameters, and 2:4 at 50%. 7 settings per model.
  - **Damage map.** Per-capability damage on our 1,000-question suite (`kdcore/eval/`), drawn as 7-axis radars, one axis per suite category (= the 7 capabilities of the recovery pool): knowledge 210, reasoning 160, language 200, math 100, calculation 150, code 100, instruction 80. Damage measure (`kept`): of the items the dense model gets right, the fraction the pruned model still gets right. `run_damage_map.py` skips the higher levels of a method once a level collapses (mean kept < 0.3); every skip is listed in one table, `results/damage_map/skipped.md`. The first 680-question suite is `data/eval_suite_v1.jsonl` with results in `results/eval_v1/`; do not mix the two. Also record perplexity, latency and memory.
    - Do not use perplexity as a damage measure for Gemma 4. The dense it-checkpoint already scores about 220 on WikiText-2, and pruning can lower it.
    - Perplexity hides capability collapse: Qwen3-0.6B at 15% width went from 17.8 to 36.5 perplexity while its suite score fell from 0.535 to 0.16.
  - **Recovery without an online teacher.** The dense model answers prompts offline; we store the answers plus the top-20 token probabilities. The pruned student is then trained with bf16 LoRA (no QLoRA: 4-bit quantization would add its own damage). Teacher and student never share the GPU. Prompts: `data/recovery_pool.jsonl` (55k, train splits, same 7 capabilities as the suite, 13-gram decontaminated).
  - **Recovery candidates.** Pruning takes minutes, recovery hours, so only two settings per model are recovered: accuracy-first (most compressed setting keeping ~90% of the dense score) and speed-first (depth or 2:4). Budgets 1k / 2k / 4k from 1,000 teacher prompts per capability (3,000 took ~20 GPU-hours for 6 models); allocation rules compared on two models.
  - **Damage-aware data allocation.** Compare uniform, damage-proportional, highest-damage and damage-weighted coverage.
  - **Vision extension (§2.6, owned by Yidian Chen).** Pruning effects on the vision of Gemma 4 / Ministral 3: language model vs. vision encoder vs. visual-token pruning, and whether text-only recovery brings vision back.
- **Models.** The single source of truth is `kdcore/models.py`.
  - **Pruned (6):** `PRUNED_MODELS`.
    - Qwen3: 1.7B, 8B
    - Gemma 4: E2B, E4B (it)
    - Ministral 3: 3B, 8B (Instruct-2512-BF16, by Mistral AI; themselves pruned and distilled from Mistral Small 3.1)

    Gemma 4 and Ministral 3 are multimodal checkpoints; the text study prunes only their language model.
  - **Reference, evaluation only (4):** `REFERENCE_MODELS`. Llama-3.1-8B base with its pruned children Llama-3.1-Minitron-4B-Width-Base / Depth-Base, and Mistral Small 3.1 24B Instruct (parent of Ministral 3; `QUANTIZED_4BIT`, loaded in NF4 on the 4090). Never pruned or trained; `kdcore.pruning.prune` refuses them. Base models get few-shot prompts (`kdcore/eval/fewshot.py`).
  - **Dropped (2026-11-29):** `DROPPED_MODELS` = Qwen3-0.6B (collapses at 15% width), Llama-3.2-3B, Llama-3.1-8B-Instruct. Their results stay in `results/` as a record; do not prune or evaluate them further.
- **Deadlines.** One-page summary to Bruinlearn on Nov 30, 2026. Final report on Dec 11, 2026.

## Code layout
Design docs: `docs/damage_map.md` (pruning + evaluation), `docs/recovery.md` (teacher, LoRA, allocation).
```
kdcore/   models.py (PRUNED / REFERENCE / DROPPED_MODELS), data.py (C4 pool / WikiText-2), evaluate.py (perplexity),
          select.py (selection methods)
kdcore/pruning/  v2 pruning: arch.py (load model, optional 4-bit; find language model / layers / MLP), calibration.py
          (C4 / GSM8K / MBPP / WikiText calibration, bos_first), width.py, depth.py, semistructured.py (N:M), stats.py
          (params, latency), recipe.py (GRID; save / re-apply pruning decisions).
          Entry point: prune(model, "width" | "depth" | "2:4", calib, target=...)
kdcore/eval/  suite.py (1,000-question suite, 7 categories x easy/medium/hard -> data/eval_suite.jsonl), runner.py
          (log-likelihood MC, greedy generation, number / code / IFEval scoring), codeexec.py (subprocess + timeout),
          fewshot.py (worked examples for models without a chat template -> data/fewshot.json)
kdcore/recovery/  pool.py (recovery prompt pool -> data/recovery_pool.jsonl), teacher.py (dense model answers offline:
          answer ids + top-20 log-probs -> checkpoints/teacher/<model>/, resumable), train.py (LoRA on the live decoder
          linears, CE + optional top-k KL, finalize = merge and re-mask N:M; score_prompts = NLL gap + embedding),
          allocate.py (capability damage from the damage map; uniform / proportional / highest_damage / coverage);
          teacher_mac.py + distill_mac.py: the Mac (MPS) recovery pilot, not used by recover.py
kdcore/   pilot only (OPT): prune.py, sparsegpt.py, features.py, distill.py
scripts/  download_models.py, prune_smoke.py, build_eval_suite.py, relabel_difficulty.py (language difficulty by
          dense-model agreement), run_eval.py, prune_all.py (6 models x GRID = 42 recipes), run_damage_map.py
          (eval every recipe), plot_damage_map.py (7-axis radars + scores.md -> results/damage_map/),
          build_recovery_pool.py, generate_teacher.py (1000 prompts per capability by default), recover.py (one
          recovery run: select data, LoRA, merge, evaluate -> results/recovery/<model>/<tag>/<rule>_<budget>.json),
          pick_candidates.py (accuracy-first / speed-first per model -> results/damage_map/candidates.*),
          run_recovery_grid.py (candidates x budgets + rule comparison; skips in results/recovery/skipped.md; live
          log checkpoints/recovery_live.log), watch_recovery.py (live progress view),
          analyze_recovery.py (recovered fraction, curves, log-budget laws), measure_speed.py (idle-GPU speed,
          2:4 sparse kernels), compare_references.py (industrial children vs. parents), calib_ablation.py,
          make_talk_figures.py (slide figures -> results/figures/), md_to_docx.py (summary.docx), run_recovery_mac.py (Mac recovery pilot -> results/recovery_mac/, see its README),
          run_prelim.py + oneshot_calibration.py (pilot)
results/  pilot files; eval/<model>/<tag>.json (eval_v1/: the 680-question suite); pruning/<model>/<tag>.json; pruning_v1/ (first pruning version for the
          6 models: Block Influence depth, no width compensation, 15-45% grid); damage_map/
```
Pruning implementation notes:
- **Removed layers.** Depth pruning replaces a layer with a pass-through `SkippedLayer` rather than deleting it, so layer indices stay valid. Gemma 4 indexes its per-layer embeddings, `layer_types` and KV sharing by layer position. Depth pruning never removes the first layer, the last layer, or Gemma's KV "store" layers. The greedy criterion scores on 16 calibration chunks and takes about a minute per model.
- **Pruned models are saved as recipes, not weights.** They cannot be reloaded with `from_pretrained`. `prune_all.py` saves
  `checkpoints/pruned/<model>/<tag>.pt` (kept channels + down_proj bias / removed layers / bit-packed 2:4 masks; gitignored,
  ~1 GB for a 2:4 8B model) and a JSON copy plus size, perplexity and latency in `results/pruning/` (committed). Load the
  dense model and call `apply_recipe(model, torch.load(path, weights_only=False))`; this reproduces the pruned model exactly.
  Old recipes of the first pruning version are in `checkpoints/pruned_v1/`.
- **BOS token.** Gemma needs a leading BOS. `load_calibration` already does this; apply `bos_first()` to any token chunks you evaluate.
- **2:4 acceleration.** `semistructured.prune(..., accelerate=True)` converts the weights to sparse tensor-core format. This has not been verified on Windows yet.
- **Language difficulty** is relabeled from dense-model agreement (`relabel_difficulty.py`: all correct = easy, >= 2/3 = medium). Rerun it if `PRUNED_MODELS` changes; item ids and contents do not change.

## Environment
- **Machine.** Windows 11, RTX 4090 24GB, driver CUDA 13.3. The school cluster can be requested for larger grids.
- **Python.** Use the project venv, never the system Python: `.venv/Scripts/python` (Python 3.12).
  - Installed: torch 2.15.0+cu132, transformers 5.24.1, datasets 5.2.0, peft 0.22.0, bitsandbytes 0.50.2, lm_eval 0.4.13, matplotlib.
  - Reinstall: `pip install torch --index-url https://download.pytorch.org/whl/cu132`, then `pip install -r requirements.txt`.
- **Hugging Face.** Logged in as `cunxin`, with access to the gated Llama repos. Models live in the default cache (`~/.cache/huggingface/hub`).
- **Windows quirks.**
  - Open text files with `encoding="utf-8"`; the default codec is GBK. Set `PYTHONIOENCODING=utf-8` for scripts that print model output.
  - Triton is unavailable; the "triton not found" warning is harmless.
  - vLLM does not run natively; use HF `generate` or WSL.
  - Exceeding GPU memory does not fail on Windows: the driver spills into shared system memory and runs ~10x slower.
    Teacher prompts over 4,000 characters are dropped for this reason (`MAX_PROMPT_CHARS` in `teacher.py`).
  - `KD_GPU_GB=18` caps the GPU memory our scripts use (model loading + auto batch), e.g. to share the GPU.

## Commands
```bash
.venv/Scripts/python scripts/run_prelim.py --pool 40 --budget 8 --steps 4 --wiki_segments 2 --out <scratch>/tiny.json  # smoke test, ~1 min
.venv/Scripts/python scripts/download_models.py [repo ids...]   # pruned + reference models by default
.venv/Scripts/python scripts/prune_all.py && .venv/Scripts/python scripts/run_damage_map.py && .venv/Scripts/python scripts/plot_damage_map.py
```

## Git
- `personal` = `CunXin1/cs260d-kd-coreset` (private). `main` tracks it.
- `origin` = `martinjingyu/cs260d-kd-coreset`. CunXin1 has write access. Push to both when asked.

## Progress (as of 2026-11-29)
- [x] v1 pilot on OPT-125M, with results in `results/`
- [x] v2 proposal and summary, including the vision extension, team names and the first v2 findings
- [x] Environment, model downloads (6 pruned, 4 references incl. Mistral Small 3.1 24B), load tests (max 18GB, Ministral-3-8B)
- [x] Eval suite (1,000 questions, 7 categories x easy/medium/hard; v1 had 680), own runner (code runs on Windows), few-shot for base models
- [x] Dense baselines for all pruned, dropped and reference models (Mistral Small 3.1 still to run)
- [x] Recovery prompt pool (55k)
- [x] Pruning v2: greedy loss-based depth, width with bias compensation, 7-setting GRID
- [ ] Prune 6 models x GRID and run the damage map (running), then Mistral Small 3.1 (4-bit) and the radar plots
- [ ] Submit the one-page summary (Nov 30). Still to verify citations (Self-Data Distillation, LLM-KICK)
- [ ] Verify the 2:4 sparse tensor-core speed-up (`accelerate=True`)
- [x] Damage map for 6 models, references, speed on an idle GPU (2:4 gives no speed-up on Windows)
- [x] Teacher answers (1,000 per capability) for all 6 models; width recovery at 1k / 2k / 4k for all 6
- [x] Qwen3-8B recipe experiments at 4k: width 20% (0.85), 3 epochs (0.78), LoRA r64 (0.77)
- [x] Depth 10% recovery at 1k / 2k / 4k for all 6 (recovers 26-52% of the loss vs. 10-31% for width)
- [ ] Allocation-rule comparison on two models
- [ ] Vision extension (Yidian Chen)
- [ ] Recovery curves, analysis, final report (Dec 11)
