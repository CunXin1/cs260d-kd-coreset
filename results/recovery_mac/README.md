# Mac recovery pilot: Qwen3-1.7B, depth 20%

The first LoRA recovery run, made on a 16GB MacBook Air (Apple MPS) before the team pipeline (`scripts/recover.py`)
existed. It is small and starts from a collapsed setting, so it is a sanity check of offline-teacher KD, not a point on
the recovery curves. Code: `scripts/run_recovery_mac.py`, `kdcore/recovery/teacher_mac.py`, `kdcore/recovery/distill_mac.py`.

## Setup

| | |
|---|---|
| Pruning | depth 20%, **C4 calibration**: layers 9, 12, 13, 14, 15, 25 removed (22 of 28 left), = `results/pruning_c4/Qwen__Qwen3-1.7B/depth_0.2.json`. The JSON's `pruning.source` says `results/pruning/...`, which held this C4 recipe at the time; the main (chat) recipe removes 7, 8, 14, 15, 18, 26 instead. |
| Teacher | the dense model answers 240 recovery-pool prompts (uniform over the 7 capabilities, seed 0), greedy, at most 256 tokens. Kept 189: 30 disagreed with the gold answer, 21 were truncated. Top-20 log-probs stored per answer token. |
| Student | LoRA r 16, alpha 32 on every linear of the 22 live decoder layers (13.7M trainable). Loss per answer token: cross-entropy from the renormalized teacher top-20 to the student softmax; each sequence weighted equally. 2 epochs, 8 sequences per update, lr 2e-4 (5% warmup, cosine), gradient checkpointing. |
| Evaluation | the first 40 items per category of the **680-question v1 suite** (`data/eval_suite_v1.jsonl`), 6 categories = 240 items. Instruction following was skipped (`lm_eval` not installed on the Mac). Dense scores are the v1 dense run on the same items. |
| Cost | 202 min: teacher 95, evaluations 72, training 25, KL 10. |

## Results (accuracy)

| | knowledge | reasoning | language | math | calculation | code | overall |
|---|---|---|---|---|---|---|---|
| pruned | 0.200 | 0.275 | 0.475 | 0.025 | 0.025 | 0.000 | 0.167 |
| recovered | 0.275 | 0.350 | 0.475 | 0.350 | 0.375 | 0.125 | 0.325 |
| dense | 0.700 | 0.975 | 0.575 | 0.925 | 0.875 | 0.625 | 0.779 |

Mean token KL(teacher top-20 ‖ student) on the 189 training answers: 1.35 before, 0.48 after.

## Reading

- About a quarter of the lost accuracy comes back: (0.325 − 0.167) / (0.779 − 0.167) = 0.26.
- The gain is on generated answers, and much of it is the answer format. GSM8K answers ending in `#### <number>`:
  0/40 pruned, 27/40 recovered (14/40 correct). Arithmetic recovers only one-step problems: two-digit addition
  0 → 5/10, subtraction 0 → 8/10, multiplication 0 → 2/10; single-digit three-operation problems 1 → 0/10.
- Multiple-choice categories are scored by log-likelihood, so the output format does not matter there, and they
  barely move: knowledge 0.20 → 0.275 with chance at 0.25. 189 answers do not put back what six layers held.
- 40 items per category: a 95% interval is about ±15 points, so only the large changes are reliable.
- Implication for the main runs: recover settings that still keep most of the dense model (the candidates in
  `results/damage_map/candidates.md`), and report multiple-choice and generated categories separately.

## Running on a Mac

```bash
PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6 .venv/bin/python scripts/run_recovery_mac.py --method depth --target 0.2 \
    --calib c4 --n_prompts 240 --eval_per_cat 40 --teacher_batch 8 --gen_batch 16
```

- `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6` and teacher batch 8 keep generation near 8GB; otherwise the MPS allocator
  grows to 16GB+ and the machine swaps.
- On MPS (torch 2.11, macOS 14), `torch.gather` with int64 indices over the 152k vocabulary aborts the process. The
  Mac code indexes instead, and `kdcore/eval/runner.py:score_mc` does the same. `kdcore/recovery/train.py` still uses
  `gather`, which is fine on CUDA.
- Caches (gitignored): teacher set in `checkpoints/teacher_mac/`, LoRA adapter in `checkpoints/recovery_mac/`.
