# Recovery: offline teacher, LoRA distillation, damage-aware data

How a pruned model is brought back, what the code does, and why it is built this way. Code: `kdcore/recovery/`,
`scripts/generate_teacher.py`, `scripts/recover.py`.

## Pipeline

```
Step 1, once per model (generate_teacher.py)          Step 2, once per experiment (recover.py)
-------------------------------------------          ------------------------------------------------
recovery pool: 55k train-split prompts                load the dense model, apply the pruning recipe
  -> 1,000 per capability (seeded)                       -> pick N prompts from the stored answers
the dense model answers each prompt                       (allocation rule, uses the damage map)
  -> store: answer tokens + top-20 log-probs          add LoRA, train on the teacher answers
     at every position, right/wrong vs. gold             -> merge LoRA (re-mask for 2:4)
checkpoints/teacher/<model>/                             -> evaluate on the 1,000-question suite
                                                      results/recovery/<model>/<setting>/<rule>_<N>.json
```

Teacher and student never share the GPU. Online distillation needs both models in memory plus the student's
gradients and optimizer state, which does not fit on a 24GB GPU for 8B models. The stored answers are also reused
by every recovery run of that model, so the teacher cost is paid once.

## Step 1: teacher answers (`teacher.py`)

- **Teacher = the same model before pruning.** The tokenizer is identical, so the stored probabilities line up
  token by token with the student's, and the goal of recovery is exactly "back to the dense model".
- **Prompts.** `data/recovery_pool.jsonl` (`pool.py`): train splits of public datasets in the same 7 capabilities
  as the evaluation suite, 13-gram decontaminated against the suite. Each capability is sampled with a fixed seed,
  so every teacher answers the same prompts.
- **Decoding.** Greedy, with the model's chat template (Qwen3 in non-thinking mode), the same as evaluation.
- **What is stored per prompt.**
  - `answer_ids`: the answer tokens, up to and including the end-of-turn token.
  - `topk_ids`, `topk_logprobs` [T, 20]: the teacher's 20 most likely next tokens and their log-probabilities at
    every answer position. A `LogitsProcessor` records them during generation, at no extra cost. They are the
    "soft labels" for the KL term.
  - `correct`: whether the answer matches the pool's gold answer (multiple-choice letter or number), or None.
  - `truncated`: the answer hit the token limit.
- **Storage.** Shards of 512 records per capability in `checkpoints/teacher/<model>/` (gitignored), plus
  `index.json` (finished ids) and `stats.json`. Generation can be stopped and resumed.
- **Cost.** Measured on the 4090 for 21,000 prompts (3,000 per capability): Qwen3-1.7B 1 h 45 min, Qwen3-8B about 3 h;
  long answers (instruction, code, math) take most of it. We therefore use 1,000 per capability (7,000 prompts). The
  1,000 are the first 1,000 of the seeded 3,000 draw (`sample_prompts`), so a set can be extended later and every
  model answers the same prompts.

## Step 2: LoRA recovery (`train.py`, `recover.py`)

1. **Rebuild the pruned model.** Load the dense checkpoint and `apply_recipe` (exactly the pruned model that the
   damage map evaluated).
2. **Choose the data** (`allocate.py`, below).
3. **Add LoRA.** Low-rank adapters (r = 16, alpha = 32, dropout 0.05) on every linear layer of the live decoder
   layers, and nowhere else: not on removed layers, not on the vision or audio towers. The pruned weights stay
   frozen in bf16; the adapters are trained in fp32. No QLoRA: 4-bit quantization would add damage of its own and
   blur what recovery repairs.
4. **Loss**, on the answer tokens only (the prompt is given, not learned):
   - cross-entropy to the teacher's tokens (sequence-level KD: "copy the teacher's answer");
   - plus `kd_weight` × KL(teacher top-20 ‖ student), with the teacher distribution renormalized over its 20
     tokens ("match how the teacher weighs the alternatives"). `kd_weight = 0` uses answers only.
   - Teacher answers that disagree with the gold answer are dropped (`correct_only`).
5. **Training.** AdamW, lr 2e-4, 3% warmup then cosine decay, one example per forward pass, 8 per update,
   gradient clipping at 1.0, gradient checkpointing, 1 epoch by default.
6. **Finalize.** Merge the adapters into the weights, so inference costs nothing extra. For 2:4 the merged update
   is dense, so the 2:4 mask is applied again: the recovered model stays truly 2:4 sparse and keeps its speed-up.
7. **Evaluate** on the 1,000-question suite. Recovered fraction per capability:
   (score_recovered − score_pruned) / (score_dense − score_pruned).

The adapter is saved to `checkpoints/recovered/<model>/<setting>/<run>/` and can be reloaded with
`load_recovered(model, adapter_dir, recipe)`.

## Choosing the data (`allocate.py`)

Two decisions for a budget of N prompts: how many per capability, and which ones within a capability.

| Rule | Prompts per capability | Which prompts |
|---|---|---|
| `uniform` | equal | random |
| `proportional` | proportional to the capability's damage | random |
| `highest_damage` | proportional | largest gap between the student's and the teacher's NLL of the teacher answer |
| `coverage` | proportional | facility location over prompt embeddings, each prompt weighted by its NLL gap |

- **Capability damage** comes from the damage map: 1 − kept, where kept is the fraction of the suite items the
  dense model answers correctly that the pruned model still answers correctly.
- **Per-prompt damage** (`score_prompts`): the pruned student's mean NLL of the teacher answer minus the
  teacher's own (minus its top-1 log-prob). High means "the pruning broke what this prompt needs". In the pilot,
  focusing on such data came within 2.7 perplexity points of the whole pool with 6.4% of it.
- **Coverage** keeps diversity: F(S) = Σ_i d_i · max_{j∈S} s_ij, greedy (the pilot's `select.facility_location`),
  on at most 4,000 candidates per capability.
- If a capability has fewer prompts than its share, the rest goes to the other capabilities.

## Which settings are recovered

Pruning a setting takes minutes, recovering it hours. So the damage map picks two candidates per model:

- **accuracy-first:** the most compressed setting that keeps about 90% of the dense score (likely width);
- **speed-first:** depth or 2:4, which lose more but run faster. Depth-pruned models look worse right after
  pruning and can recover a lot (Minitron), so they are not judged before recovery.

Both are recovered at N = 1k / 2k / 4k prompts (36 runs over 6 models; width first, depth with the remaining
time; Gemma E4B uses width 30% like the other larger models); the four rules are compared on two
models at one budget (8 runs). The final answer per model is its best setting after recovery.

## Running the whole grid

```bash
python scripts/pick_candidates.py                  # results/damage_map/candidates.{json,md}, tradeoff.png
python scripts/run_recovery_grid.py --compare_models Qwen/Qwen3-1.7B mistralai/Ministral-3-3B-Instruct-2512-BF16
python scripts/analyze_recovery.py                 # results/recovery/summary.md, curves.png, rules.png
```

`run_recovery_grid.py` generates missing teacher answers first, skips finished runs, and lists every run it could
not do in `results/recovery/skipped.md`. `analyze_recovery.py` reports, per capability, the recovered fraction
(kept after − kept before) / (1 − kept before) and fits it against log2(budget): the slope is the gain per
doubling of the recovery data.

## Commands

```bash
python scripts/generate_teacher.py --model Qwen/Qwen3-1.7B                      # 1,000 prompts per capability
python scripts/recover.py --model Qwen/Qwen3-1.7B --method width --target 0.3 --budget 4000 --rule proportional
python scripts/recover.py --model Qwen/Qwen3-1.7B --method 2:4 --budget 1000 --rule coverage --kd_weight 0.5
```

Options of `recover.py`: `--epochs`, `--lr`, `--grad_accum`, `--lora_r`, `--kd_weight`, `--max_len`, `--seed`,
`--no_eval`.
