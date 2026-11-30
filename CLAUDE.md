# CLAUDE.md

CS 260D (UCLA, Fall 2026) course project on pruning LLMs and recovering them with data.

## Project
- **v1 (done, pilot).** Results in `results/`, summarized in §4 of `proposal.md` (the v1 proposal and summary were removed; they are in git history). OPT-125M with 50% of MLP channels pruned, online KD recovery, and a comparison of data-selection methods (random, highest-KL, CRAIG-KD, damage-weighted coverage). Keep `results/` unchanged; it is the record of the pilot.
- **v2 (current direction).** `proposal.md`, `summary.md`. *What does pruning break, and what brings it back?*
  - **Pruning methods.** Three methods in `kdcore/pruning/`:
    - **depth:** remove whole layers by Block Influence;
    - **width:** remove MLP channels by Wanda-sp score;
    - **2:4:** semi-structured sparsity by Wanda score.

    No attention-head pruning. Methods are compared at matched removal of decoder-block parameters: 15 / 25 / 35 / 45% for depth and width, and the fixed 50% for 2:4.
  - **Damage map.** Per-capability retained fraction via lm-eval: MMLU, ARC-C, HellaSwag, GSM8K, MBPP/HumanEval, IFEval, perplexity. Also record latency and memory.
    - Do not use perplexity as a damage measure for Gemma 4. The dense it-checkpoint already scores about 220 on WikiText-2, and pruning can lower it.
  - **Recovery without an online teacher.** The dense model answers prompts offline; we store the answers plus the top-20 token probabilities. The pruned student is then trained with bf16 LoRA (no QLoRA: 4-bit quantization would add its own damage). Teacher and student never share the GPU.
  - **Damage-aware data allocation.** Compare uniform, damage-proportional, highest-damage and damage-weighted coverage.
  - **Recovery laws.** Recovered fraction as a function of family × size × pruning method and level × budget × allocation rule.
  - **Vision extension (§2.6, owned by Yidian Chen).** Pruning effects on the vision of Gemma 4 / Ministral 3: language model vs. vision encoder vs. visual-token pruning, and whether text-only recovery brings vision back.
- **Models.** The single source of truth is `kdcore/models.py`.
  - **Pruned (8):** `PRUNED_MODELS`.
    - Qwen3: 0.6B, 8B
    - Llama: 3.2-3B, 3.1-8B (Instruct)
    - Gemma 4: E2B, E4B (it)
    - Ministral 3: 3B, 8B (Instruct-2512-BF16, by Mistral AI)

    Gemma 4 and Ministral 3 are multimodal checkpoints; the text study prunes only their language model.
  - **Reference, evaluation only (3):** `REFERENCE_MODELS`. Llama-3.1-8B base, Llama-3.1-Minitron-4B-Width-Base and Llama-3.1-Minitron-4B-Depth-Base. They are never pruned or trained, and `kdcore.pruning.prune` refuses them.
  - **Removed from the study:** Qwen3-1.7B, Qwen3-4B and Llama-3.2-1B. Do not support or test them.
- **Deadlines.** One-page summary to Bruinlearn on Nov 30, 2026. Final report on Dec 11, 2026.

## Code layout
```
kdcore/   models.py (PRUNED_MODELS / REFERENCE_MODELS), data.py (C4 pool / WikiText-2), evaluate.py (perplexity),
          select.py (selection methods)
kdcore/pruning/  v2 pruning: arch.py (load model, find language model / layers / MLP), calibration.py (C4 / GSM8K / MBPP /
          WikiText calibration, bos_first), width.py, depth.py, semistructured.py (2:4), stats.py (params, latency),
          recipe.py (save / re-apply pruning decisions). Entry point: prune(model, "width" | "depth" | "2:4", calib, target=...)
kdcore/   pilot only (OPT): prune.py, sparsegpt.py, features.py, distill.py
kdcore/eval/  suite.py (680-question suite, 7 categories x easy/medium/hard -> data/eval_suite.jsonl), runner.py
          (log-likelihood MC, greedy generation, number / code / IFEval scoring), codeexec.py (subprocess + timeout)
scripts/  download_models.py, prune_smoke.py (dense vs. 3 methods per model), build_eval_suite.py, run_eval.py,
          prune_all.py (72 recipes: 8 models x width/depth 15-45% + 2:4), run_damage_map.py (eval every recipe),
          plot_damage_map.py (10-axis radars + scores.md -> results/damage_map/), run_prelim.py + oneshot_calibration.py (pilot)
```
Pruning implementation notes:
- **Removed layers.** Depth pruning replaces a layer with a pass-through `SkippedLayer` rather than deleting it, so layer indices stay valid. Gemma 4 indexes its per-layer embeddings, `layer_types` and KV sharing by layer position. Depth pruning never removes the first layer, the last layer, or Gemma's KV "store" layers.
- **Pruned models are saved as recipes, not weights.** They cannot be reloaded with `from_pretrained`. `prune_all.py` saves
  `checkpoints/pruned/<model>/<tag>.pt` (kept channels / removed layers / bit-packed 2:4 masks; gitignored, ~1 GB for a 2:4
  8B model) and a JSON copy plus size, perplexity and latency in `results/pruning/` (committed). Load the dense model and
  call `apply_recipe(model, torch.load(path, weights_only=False))`; this reproduces the pruned model exactly.
- **BOS token.** Gemma needs a leading BOS. `load_calibration` already does this; apply `bos_first()` to any token chunks you evaluate.
- **2:4 acceleration.** `semistructured.prune(..., accelerate=True)` converts the weights to sparse tensor-core format. This has not been verified on Windows yet.

## Environment
- **Machine.** Windows 11, RTX 4090 24GB, driver CUDA 13.3. The school cluster can be requested for larger grids.
- **Python.** Use the project venv, never the system Python: `.venv/Scripts/python` (Python 3.12).
  - Installed: torch 2.15.0+cu132, transformers 5.24.1, datasets 5.2.0, peft 0.22.0, bitsandbytes 0.50.2, lm_eval 0.4.13.
  - Reinstall: `pip install torch --index-url https://download.pytorch.org/whl/cu132`, then `pip install -r requirements.txt`.
- **Hugging Face.** Logged in as `cunxin`, with access to the gated Llama repos. Models live in the default cache (`~/.cache/huggingface/hub`).
- **Windows quirks.**
  - Open text files with `encoding="utf-8"`; the default codec is GBK.
  - Triton is unavailable; the "triton not found" warning is harmless.
  - vLLM does not run natively; use HF `generate` or WSL.

## Commands
```bash
.venv/Scripts/python scripts/run_prelim.py --pool 40 --budget 8 --steps 4 --wiki_segments 2 --out <scratch>/tiny.json  # smoke test, ~1 min
.venv/Scripts/python scripts/download_models.py [repo ids...]   # 8 pruned + 3 reference models by default (~125GB)
```

## Git
- `personal` = `CunXin1/cs260d-kd-coreset` (private). `main` tracks it, so push here.
- `origin` = `martinjingyu/cs260d-kd-coreset`. Account CunXin1 has no write access yet, so pushes there fail with 403.

## Progress (as of 2026-11-29)
- [x] v1 pilot on OPT-125M, with results in `results/`
- [x] v2 proposal and summary, including the vision extension (pushed to `personal`)
- [x] Environment: venv with the latest packages, CUDA verified, smoke test passes on the 4090
- [x] UTF-8 fix in `kdcore/data.py`; updated `requirements.txt` and README setup
- [x] All 8 pruned and 3 reference models downloaded and load-tested on the 4090 (max 18GB, Ministral-3-8B)
- [x] `kdcore/pruning/` with depth / width / 2:4, smoke-tested on Qwen3-0.6B, Llama-3.2-3B, Gemma-4-E2B and Ministral-3-3B
  - Width hurts least at matched removal; depth decodes fastest.
  - Block Influence collapses Gemma-4-E2B, because it removes the KV-sharing tail layers.
- [ ] Submit the one-page summary (Nov 30). Team: Ruibo Sun, Yidian Chen, Jingyu Huang. Still to verify citations (Self-Data Distillation, LLM-KICK); submitting v2 (`summary.md`)
- [ ] Verify the 2:4 sparse tensor-core speed-up (`accelerate=True`)
- [x] Eval suite: 680 questions (knowledge / reasoning / language / math / calculation / code / instruction), each
      with easy-medium-hard tiers, own runner (code runs on Windows). Qwen3-0.6B dense: 5.5 min, overall 0.535
- [x] Dense baselines for all 8 + 3 references. Reference base models score near 0 on generation tasks with the plain
      prompt (they answer first, then explain); needs few-shot prompts and a better number parser
- [ ] Prune all 8 models (72 recipes, `prune_all.py`), then the damage map (`run_damage_map.py`, `plot_damage_map.py`)
- [ ] Offline teacher generation (answers + top-20 probabilities) and the bf16 LoRA recovery grid
- [ ] Vision extension (Yidian Chen)
- [ ] Recovery curves, analysis, final report (Dec 11)
