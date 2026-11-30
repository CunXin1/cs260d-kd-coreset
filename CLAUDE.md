# CLAUDE.md

CS 260D (UCLA, Fall 2026) course project on pruning LLMs and recovering them with data.

## Project
- **v1 (done, pilot).** `proposal.md`, `summary_onepage.md`, results in `results/`. OPT-125M with 50% of MLP channels pruned, online KD recovery, and a comparison of data-selection methods (random, highest-KL, CRAIG-KD, damage-weighted coverage). Keep these files unchanged; they are the record of the pilot.
- **v2 (current direction).** `proposal2.md`, `summary2.md`. *What does pruning break, and what brings it back?*
  - **Damage map.** Structured MLP-channel pruning (keep ratios 0.75 / 0.6 / 0.5 / 0.35), then per-capability retained fraction via lm-eval: MMLU, ARC-C, HellaSwag, GSM8K, MBPP/HumanEval, IFEval, perplexity.
  - **Recovery without an online teacher.** The dense model answers prompts offline; we store the answers plus the top-20 token probabilities. The pruned student is then trained with LoRA / QLoRA. Teacher and student never share the GPU.
  - **Damage-aware data allocation.** Compare uniform, damage-proportional, highest-damage and damage-weighted coverage.
  - **Recovery laws.** Recovered fraction as a function of family × size × keep ratio × budget × allocation rule.
  - **Vision extension (§2.6, owned by Yidian Chen).** Pruning effects on the vision of Gemma 4 / Ministral 3: language model vs. vision encoder vs. visual-token pruning, and whether text-only recovery brings vision back.
- **Models (cap 8B).**
  - Qwen3: 0.6B, 1.7B, 4B, 8B
  - Llama: 3.2-1B, 3.2-3B, 3.1-8B (Instruct)
  - Gemma 4: E2B, E4B (it)
  - Ministral 3: 3B, 8B (Instruct-2512-BF16, by Mistral AI)

  Gemma 4 and Ministral 3 are multimodal checkpoints; the text study prunes only their language model.
- **Deadlines.** One-page summary to Bruinlearn on Nov 30, 2026. Final report on Dec 11, 2026.

## Code layout
```
kdcore/   data.py (C4 pool / WikiText-2), prune.py (OPT-only MLP-channel pruning), features.py (KD-gradient proxy, KL),
          select.py (selection methods), distill.py (online KD loop), sparsegpt.py, evaluate.py (perplexity)
scripts/  run_prelim.py (v1 experiment), oneshot_calibration.py, download_models.py (v2 model set)
```
`prune.py` and `sparsegpt.py` assume OPT (`model.model.decoder.layers`, `fc1`/`fc2`). v2 needs gated-MLP support: `model.model.layers`, `mlp.gate_proj` / `up_proj` / `down_proj`. For multimodal checkpoints, the language model is nested inside the wrapper.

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
.venv/Scripts/python scripts/download_models.py [repo ids...]   # all v2 models by default (~107GB)
```

## Git
- `personal` = `CunXin1/cs260d-kd-coreset` (private). `main` tracks it, so push here.
- `origin` = `martinjingyu/cs260d-kd-coreset`. Account CunXin1 has no write access yet, so pushes there fail with 403.

## Progress (as of 2026-11-29)
- [x] v1 pilot on OPT-125M, with results in `results/`
- [x] v2 proposal and summary, including the vision extension (pushed to `personal`)
- [x] Environment: venv with the latest packages, CUDA verified, smoke test passes on the 4090
- [x] UTF-8 fix in `kdcore/data.py`; updated `requirements.txt` and README setup (not yet committed)
- [ ] Download all 11 v2 models (`scripts/download_models.py`, in progress)
- [ ] Submit the one-page summary (Nov 30): fill in team names, verify citations (Self-Data Distillation, LLM-KICK), decide between v1 and v2
- [ ] Port pruning to gated-MLP models (Qwen3 / Llama / Gemma 4 / Ministral 3); smoke test on Qwen3-0.6B
- [ ] lm-eval harness and the damage map (≤2B models first, then 3–8B)
- [ ] Offline teacher generation (answers + top-20 probabilities) and the LoRA / QLoRA recovery grid
- [ ] Vision extension (Yidian Chen)
- [ ] Recovery curves, analysis, final report (Dec 11)
