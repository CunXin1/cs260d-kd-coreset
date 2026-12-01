# Mac exploration: training-free repair after structured pruning (Qwen3-1.7B)

This is a small-model study run on a 16GB MacBook Air (Apple MPS) on 2026-11-30 and 12-01. It asks two questions:

- How much of the damage from structured pruning can be repaired without training?
- Does that repair still help once LoRA recovery is added?

Code is in `explore/`; every evaluated configuration is a row of `runs.jsonl`.

## Setup

- **Model and budget.** Qwen3-1.7B with 20% of decoder-block parameters removed (30% in two runs).
- **Calibration.** 64 × 512 tokens, packed from 280 recovery-pool prompts that the dense model answered in its chat template. The cache is `checkpoints/explore_mac/chatpool_40x7_s0.pt`.
- **Evaluation.** A fast loop runs on every configuration; finalists also get a generation subset.
  - **MC kept:** all 570 multiple-choice items of the 1,000-question suite (MMLU, ARC, HellaSwag, Winogrande). "Kept" is the share of the dense model's correct items that are still correct. It uses a shared-context scorer that matches `runner.score_mc` on 197 of 200 items.
  - **Fidelity:** mean token KL(dense top-20 ‖ pruned) and greedy-token agreement on 84 held-out dense chat answers.
  - **Gen kept:** 130 generated items (calculation 50, math 40, code 40), scored as in the suite.
- **Noise.** Changing the calibration sample (two seeds) moves MC kept by about ±0.01 and KL by about ±0.03.

## Methods (`explore/prune_lib.py`)

- **Sequential pruning.** Each layer is pruned on activations that come through the already-pruned layers before it, as in SparseGPT.
- **Refit.** After channel selection, `down_proj` and a new bias are refit by ridge least squares that is *shrunk toward the FLAP weights*:
  `X* = (ÃᵀÃ + λD)⁻¹ (ÃᵀT + λ D X⁰)`, with D = diag(ÃᵀÃ) and λ = 1.
  - **Target `lsp`:** the layer's own unpruned MLP output.
  - **Target `lsg`:** the dense model's hidden state minus the pruned residual stream, so each layer also absorbs the error of the layers before it.
- **Structured OBS selection.** Channels are removed in blocks of 32 using `‖W_down[:,c]‖² / [H⁻¹]_cc`, with exact block updates of W and H⁻¹.
- **Depth.** Layers are chosen by the greedy calibration-loss order. Each run of removed layers can be replaced by a closed-form linear map `y = x + Mx + b` (ridge toward the identity).
- **Hybrid.** The first n layers of the greedy order are removed, and width makes up the rest of the 20%.

## Results (20% of block parameters removed)

| Configuration | MC kept | KL ↓ | Gen kept |
|---|---|---|---|
| Team one-shot Wanda-sp + FLAP (`kdcore/pruning/width.py`) | 0.670 | 0.790 | 0.568 |
| Sequential + FLAP | 0.686 | 0.806 | |
| Plain ridge LS, shrunk to 0 | **0.324** | 2.126 | |
| LS + FLAP prior, local target (lsp) | 0.710 | 0.595 | |
| LS + FLAP prior, global target (lsg); 2 seeds | 0.714–0.725 | 0.556–0.589 | 0.626 |
| lsg with 128 calibration chunks | 0.737 | 0.553 | |
| Structured OBS (damping 1) | 0.734 | 0.580 | |
| OBS + lsg | 0.743 | 0.575 | |
| Team + LoRA (r 16, 323 dense answers, 1 epoch, 13 min) | 0.701 | 0.362 | 0.617 |
| **OBS + lsg + LoRA** | **0.744** | **0.316** | **0.706** |
| Depth: 6 layers, pass-through | 0.415 | 1.337 | |
| Depth: 6 layers, linear replacement | 0.519 | 1.234 | |
| Depth: 6 layers, linear + lsg on the other layers | 0.522 | 1.189 | |
| Hybrid: 2 layers + width, lsg | 0.704 | 0.646 | |
| Hybrid: 3 layers + width, lsg | 0.689 | 0.737 | |
| Width 30%: team → lsg | 0.561 → 0.607 | 1.261 → 1.066 | |

Decode speed was measured on the MacBook (batch 1, 512-token prompt, 128 new tokens; `speed.json`):

| Configuration | Decode speed (tokens/s) |
|---|---|
| dense | 16.1 |
| width 20% | 15.8 |
| hybrid, 2 layers | 16.7 |
| hybrid, 3 layers | 16.8 |
| depth, 6 layers, linear replacement | 20.6 |
| depth, 6 layers, pass-through | 22.4 |

Prefill times from the same single-process run are not reliable, and a per-process re-measure did not finish.

## Takeaways

1. **The repair, not the selection order, is what helps.** The FLAP prior is essential: plain least squares overfits the 32k correlated calibration tokens and halves MC kept. `debug_ls.py` shows that held-out reconstruction error falls 6–46% with the prior in the four layers checked.
2. **The refit and LoRA stack.** The refit alone matches LoRA alone on generation and beats it on MC. Refit + LoRA is best on all three metrics.
3. **Only removing whole layers speeds up decoding.** Even with the refit, 2–3 removed layers stay above the team's width baseline, but on MPS they barely speed decoding up. Beyond that, the damage needs training.
4. **Negative results.**
   - Non-uniform per-layer ratios from a loss-sensitivity probe (`alloc.py`) gave MC kept 0.734 but worse KL (0.705).
   - The global target for depth replacements did not help.

## Not finished

The following runs stalled after about 12 hours of runs, when swap had reached 12–16GB; reboot before rerunning:

- Hybrid + LoRA and depth + LoRA (`queue_f.sh`).
- Generation for OBS + lsg without training (`queue_g.sh`).
- The per-process speed re-measure (`queue_e.sh`).

## Running

```bash
cd explore && export PYTHONPATH=.. PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6
../.venv/bin/python prepare.py                                   # chat pool + dense fidelity reference
../.venv/bin/python run.py --tag w20_obs_lsg --select obs --damp 1.0 --recon lsg [--gen]
../.venv/bin/python recover.py --tag w20_obs_lsg --select obs --damp 1.0 --recon lsg --epochs 1 --gen
```

Generation on the Mac must use batch 8 or less, with the MPS cache freed after every batch; otherwise memory grows past 12GB.

### Aligned with the damage map (run on the 4090)

The table above uses our own 280-record chat calibration sample. The damage map used `get_calibration("chat", n=64)`, a different chat sample, and with it the team baseline keeps 0.744 mean MC instead of 0.670. To compare on exactly the damage map's calibration and dense reference, run:

```bash
cd explore && export PYTHONPATH=..
python run.py --tag team_w20_aligned --engine oneshot --recon bias --calib team --ref team   # should reproduce scores.md
python run.py --tag ours_w20_aligned --select obs --damp 1.0 --recon lsg --calib team --ref team
```

- **`--calib team`** loads `checkpoints/calib/<model>_chat_64x512.pt`. On a Mac it is generated with the same seed and prompts, using batches of 8.
- **`--ref team`** scores MC per item (= `runner.score_mc`) and computes kept against `results/eval/<model>/dense.json`.
- **KL** uses the 84 frozen held-out answers in `fid84_Qwen__Qwen3-1.7B.pt`. It is force-added despite `*.pt` in `.gitignore`.
